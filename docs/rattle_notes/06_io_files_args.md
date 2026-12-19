# 06 — File IO, standard streams, arguments, environment, exit codes, time, and the `#[unconfined]` rule

All paths below are relative to the Rattle checkout `rattle/` (the compiler repo), e.g. `library/std/src/fs.rt`.
Many files under `library/std/src` are **symlinks** into `third_party/rust/std/src` — use `grep -R` (capital R), not `grep -r`, or you will miss them.
Source beats docs; where they disagree it is noted.

---

## 1. The IO permission model (`#[unconfined]`) — what we must get right first

**Contract table** (`docs/GUIDE.md:88-95`, `docs/REFERENCE.md:128-135`):

| Written | Means |
|---|---|
| nothing | no UB, **does no IO of its own**; may panic or loop |
| `#[never_panics]` | doesn't panic |
| `#[total]` | doesn't panic and terminates; "A system call may block, so total code does no IO" |
| `#[unconfined]` | "may exit and do any IO, such as `println!`. Such a `main` can promise nothing" |

Every IO entry point in `std` is marked `#[unconfined]` (plus `#[partial]`, often `#[never_panics]`): `fs::read` (`fs.rt:48-51`), `File::open/create` (`fs/file.rt:56-58, 75-77`), `Read`/`Write` impls for `File` (`fs/file.rt:221-255, 271-294`), `Stdout::write/flush` (`io/streams.rt:119-137`), `Instant::now` (`time/instant.rt:16-18`), `thread::sleep` (`thread/sleeping.rt:13-15`), `process::exit` (`process.rt:13-15`), `read_dir` (`fs/directory.rt:37-40`), `RefPath::exists/is_dir` (`path/queries.rt:37-61`). The printing macros expand to `fmt::printing::output::Arguments::begin`, which is `#[unconfined]` (`fmt/printing.rt:29-31`; `macros.rt:3`: "Those that print can be called only from an unconfined function").

**Calling any of these from a confined function is a compile error**, text from `compiler/cli/rattle/src/sources.rt:227-233`:
```
the function around this uses `<callee>`, which may do any IO
mark the function `#[unconfined]`
```
and an `ensures`/`#[total]` on an unconfined `main` gives `an unconfined `main` may exit with any status, so it can't promise anything` (`compiler/proving/statements/src/error.rt:133`).

**The exception we rely on — "unconfined crates"** (`docs/REFERENCE.md:139`, `library/std/README.md:17`, `tests/dialect/README.md:13,67`, implemented in `compiler/resolve/src/definitions.rt:162-169` and `compiler/resolve/src/collect/options.rt:293-311`):

> If a crate's root is a `.rs` file, or has `#![dialect(Rust)]`, and its `main` has no clause (or is written by a macro), any function there with no clause about IO is unconfined, even in a plain Rattle module.

Precisely: `is_unconfined() = settings_of(root).unconfined_by_default && main != Main::HasClause`. So:
- Root file `main.rs` (or `main.rt` starting with `#![dialect(Rust)]`) + `fn main()` with **no** `requires/ensures/always io` → every function in the crate (including `.rt` submodules) may print, open files, read clocks, with no attribute. Evidence: `tests/files/plain/in_dialect.rs` (no attributes anywhere) vs. `tests/files/plain/no_clauses.rt` (same body, plain Rattle root → needs `#[unconfined]` on `read_two`, `run` **and** `main`).
- This holds for a **library** crate too: a Rust-dialect root library is an unconfined crate, and confined (plain, proved) code can't call its functions (`REFERENCE.md:141`). Fine for us; all our crates will be in the dialect.
- `#[unconfined]` is accepted **only on functions** (`compiler/resolve/src/attributes.rt:141`); there is no `#![unconfined]` crate attribute (zero uses in the repo). `#![total]` / `#![never_panics]` exist at crate level and would break IO.
- `#[never_panics]`/`#[total]` on `main` itself keeps the crate unconfined but makes `main_may_print()` false (`definitions.rt:168`, `options.rt:300-303`) → stdout is then **not** line-buffered and `main` itself can't print. Keep `main` unmarked.
- What a function receives (a `&mut File`, `&mut dyn Write`) may be used without the attribute; the permission is needed where the IO call is written (`REFERENCE.md:137`).

In a plain `.rt` crate without the dialect, the pattern is (`examples/zlib/benchmark/drivers/rattle/src/main.rt:25-50`):
```rust
#[unconfined]
fn main() {
    let mut arguments = env::args().skip(1);
    let task = arguments.next().unwrap();
    ...
    File::open(&path).unwrap().read_to_end(&mut input).unwrap();
    let start = Instant::now();
    ...
    let time = start.elapsed();
    io::stdout().write_all(output.get(..written).unwrap()).unwrap();
    eprintln!("{} {written}", time.as_nanos());
}
```

**Building with proofs off**: Bazel `rattle_binary(..., proved = False)` (`bazel/proofs.bzl:298`, "Whether building it checks its proofs", default True); CLI `rattle build --unproved` ("allow an executable with no verdict; build and link require this", `compiler/cli/src/arguments.rt:37`). An unproved binary still links std at O3 (`bazel/rules.bzl:10`). Tests like `tests/files/plain/BUILD.bazel:8-13` use `rattle_binary(name, srcs=["fields.rs"], root="fields.rs", deps=["//library/std"])`.

**`.rs` vs `#![dialect(Rust)]`** (`tests/dialect/README.md:7-17`): a `.rs` file is in the dialect with no attribute, covers that file alone, **cannot contain contracts, ghost code, `#![dialect(..)]` or marks like `#[total]`**, `mod name;` finds `name.rt`, `name.rs` or `name/mod.rs`. As root it makes `core` and `alloc` both name `std`. A `.rt` file with `#![dialect(Rust)]` puts its submodules in the dialect too (`README.md:3`). In the dialect structs are implicitly `Drop` (no `#[derive(Drop)]` needed), overflow/bad index panic and abort.

---

## 2. `main` signatures and exit codes

`library/std/README.md:111`: "`main` may return `()`, `!`, a `u8`, an `ExitCode` or a `Result`." Tally in the repo: `fn main()` 628×, `-> u8` 346×, `-> io::Result<()>` 24×, `-> ExitCode` 8×, `-> io::Result<ExitCode>` (`tests/programs/hello/src/main.rt:11`), `-> Result<(), Box<dyn std::error::Error>>` (`tests/first_programs/bank/src/main.rt:69`).

`library/std/src/process.rt`:
```rust
pub fn exit(code: i32) -> !                 // :15  #[partial] #[unconfined]; flushes stdout buffer, exit_group(code % 256)
pub fn id() -> u32                          // :24
pub struct ExitCode(u8);                    // :32  derive Clone, Copy, PartialEq
impl ExitCode { pub const SUCCESS: ExitCode = ExitCode(0); pub const FAILURE: ExitCode = ExitCode(1); pub fn to_u8(self) -> u8 }  // :40-48
impl From<u8> for ExitCode                  // :74
pub trait Termination { fn report(self) -> ExitCode; }   // :83-91
impl Termination for ExitCode               // :93
impl Termination for ()                     // :101  → 0
impl<T: Termination, E: Debug + Drop> Termination for Result<T, E>   // :109  Err → eprintln!("Error: {error:?}") and status 1
pub use core::process::abort;               // :5
```
`u8` is reported through `#[lang = "exit_status"]` on `to_u8` (`process.rt:43`); a `u8` main returns the status directly. Only the low 8 bits survive (`exit(-249)` → status 7, `tests/library/process/exit.rt:22` with `status = 7` in its BUILD). `process::exit` runs **no destructors** ("ends every thread at once, and drops nothing", `process.rt:11`) — `exit.stdout` has no "dropped" line. There is **no** `std::process::Command` ("There is no `Command`, since the logic doesn't allow its calls", `README.md:123`).

Minimal:
```rust
use std::process::ExitCode;
fn main() -> ExitCode {
    if bad { eprintln!("usage: ..."); return ExitCode::FAILURE; }
    ExitCode::SUCCESS
}
```

---

## 3. Paths — `&Path` does not exist; use `AsPath`

`README.md:113`: "`&Path` is the struct `RefPath`, `Box<Path>` is `BoxPath` … and `AsRef<Path>` is the trait `AsPath`." `path.rt:46`: `pub enum Path {}` with `#[ref_form(RefPath)]`; `RefPath::new<S: IntoOsStr<'a>>(text: S) -> RefPath<'a>` (`path.rt:55`), `RefPath<'a>` struct (`:64`), `.to_str(self) -> Option<&'a str>` (`:91`), `.to_string_lossy(self) -> CowStr<'a>` (`:99`), `.display(self) -> Display<'a>` (`:103`), `.file_name(self) -> Option<RefOsStr<'a>>` (`:154`), `.extension` (`:186`), `.join<P: AsPath + Drop>(self, path: P) -> PathBuf` (`:236`). `PathBuf` (`path/buffer.rt:19`), `.as_path(&self) -> RefPath<'_>` (`:46`), `.push<P: AsPath + Drop>` (`:60`), `PathBuf::from(&str)` / `From<OsString>` (used in `env/strings.rt:160-162`). `RefPath::exists/try_exists/is_file/is_dir/is_symlink` (`path/queries.rt:37-70`, all `#[unconfined]`).

Every `fs` function takes `P: AsPath + Drop`. `AsPath` (`fs/arguments.rt:12-23`) is implemented for `&str`, `String`, `&P where P: AsPath`, `RefPath<'_>`, `PathBuf`, `RefOsStr<'_>`, `OsString`, `CowPath<'_>`, `Component<'_>` (`fs/arguments.rt:25-151`). So pass `"a/b"`, `&format!("{dir}/x")`, `path_buf`, `&path_buf`, or `dir.as_path().join("x")`. References satisfy `Drop` ("A reference is `Drop`", `tests/dialect/README.md:98`).

`AsBytes` (file contents for `fs::write`) is implemented for `&[u8]`, `[u8; N]`, `&[u8; N]`, `Vec<u8>`, `&Vec<u8>`, `&str`, `String`, `&String` (`fs/arguments.rt:162-213`).

---

## 4. Reading files

`library/std/src/fs.rt`:
```rust
#[partial] #[never_panics] #[unconfined]
pub fn read<P: AsPath + Drop>(path: P) -> io::Result<Vec<u8>>            // :48-56
pub fn read_to_string<P: AsPath + Drop>(path: P) -> io::Result<String>   // :58-66  InvalidData if not UTF-8
pub fn write<P: AsPath + Drop, C: AsBytes + Drop>(path: P, contents: C) -> io::Result<()>  // :68-73  create+truncate
```
`File` (`fs/file.rt:43`): `File::open<P: AsPath + Drop>(path: P) -> io::Result<File>` (read-only, `:58`), `File::create(path)` (write, create, truncate, mode 0o666, `:77`), `File::create_new(path)` (read+write, fails if exists, `fs/options.rt:171`), `File::options() -> OpenOptions` (`fs/options.rt:161`), `file.metadata(&self) -> io::Result<Metadata>` (`fs/file.rt:98`), `file.close(self) -> io::Result<usize>` (reports the error a drop would hide, `:109`), `set_len(&self, u64)` (`fs/control.rt:34`), `sync_all/sync_data` (`:48,56`), `lock/try_lock/unlock` (`:74-102`). `Drop for File` closes (`fs/file.rt:306-314`). `Debug for File` prints `File { fd: N, .. }` (`:259`).

Traits (`io/read.rt:17-87`, `io/buf_read.rt:14-70`), imported via `use std::io::{Read, BufRead, Write, Seek}` or `use std::io::prelude::*` (`io.rt:63-65`):
```rust
pub trait Read {
    fn read(&mut self, buffer: &mut [u8]) -> Result<usize>;                 // :27  0 at end
    fn read_vectored(&mut self, buffers: &mut [IoSliceMut<'_>]) -> Result<usize>;
    fn read_to_end(&mut self, bytes: &mut Vec<u8>) -> Result<usize>;        // :37  appends
    fn read_to_string(&mut self, text: &mut String) -> Result<usize>;       // :44  appends nothing if not UTF-8
    fn read_exact(&mut self, buffer: &mut [u8]) -> Result<()>;              // :53  UnexpectedEof "failed to fill whole buffer"
    final fn by_ref(&mut self) -> &mut Self; final fn bytes(self) -> Bytes<Self>;
    final fn chain<R: Read>(self, second: R) -> Chain<Self, R>; final fn take(self, limit: u64) -> Take<Self>;
}
pub trait BufRead: Read {
    fn fill_buf(&mut self) -> Result<&[u8]>; fn consume(&mut self, count: usize);
    fn read_until(&mut self, delimiter: u8, bytes: &mut Vec<u8>) -> Result<usize>;   // :35
    fn skip_until(&mut self, delimiter: u8) -> Result<usize>;                          // :42
    fn read_line(&mut self, text: &mut String) -> Result<usize>;                       // :50
    final fn split(self, delimiter: u8) -> Split<Self>; final fn lines(self) -> Lines<Self>;  // :56, :67
}
```
`Read` is implemented for `&[u8]` (`io/read.rt:185`), `VecDeque<u8>`, `&mut R`, `Box<R>`; `BufRead` for `&[u8]`, `VecDeque<u8>`, `BufReader<R>`, `Cursor`. **`BufReader` exists** (`io/buf_reader.rt:14`): `BufReader::new(inner: R)` (`:44`), `with_capacity(capacity, inner)` (`:52`), `buffer()`, `capacity()`, `get_ref/get_mut/into_inner` (`:69-100`), impls `Read` (`:206`), `BufRead` (`:292`), `Seek` (`:355`). `Cursor` (`io/cursor.rt`), `io::copy<R: Read, W: Write>(&mut R, &mut W) -> Result<u64>` (`io/util.rt:19`), `io::read_to_string<R: Read + Drop>(reader: R) -> Result<String>` (`:77`), `io::empty/repeat/sink`.

Positional IO: `use std::os::unix::fs::FileExt;` — `read_at(&self, &mut [u8], offset: u64) -> io::Result<usize>`, `write_at`, `read_exact_at`, `write_all_at` (`fs/file/offsets.rt:12-39`, all `#[unconfined]`; "Only an unconfined function can call `write_all_at`", `README.md:40`).

`Seek` (`io/seek.rt:19-52`): `pub enum SeekFrom { Start(u64), End(i64), Current(i64) }`; `seek(&mut self, SeekFrom) -> Result<u64>`, `rewind`, `stream_position`, `seek_relative(i64)`. `File: Seek` (`fs/file.rt:297`).

Whole file → `Vec<u8>` three ways:
```rust
let bytes: Vec<u8> = std::fs::read("data/mnist_train.bin")?;                      // simplest
let mut file = std::fs::File::open(&path)?; let mut bytes = Vec::new();
file.read_to_end(&mut bytes)?;                                                     // tests/files/plain/in_dialect.rs pattern
let size = file.metadata()?.len() as usize; let mut buf = vec![0u8; size]; file.read_exact(&mut buf)?;
```
Lines (`tests/files/plain/in_dialect.rs:17-19`): `for line in BufReader::new(File::open("lines")?).lines() { println!("{}", line?); }`. Stdin: `io::stdin().read_line(&mut text)` and `io::stdin().lines()` (`io/input.rt:34,41`), `io::stdin().lock()` gives a `StdinLock: BufRead` (`:27,150`).

---

## 5. Writing files

`Write` (`io/output.rt:15-70`):
```rust
pub trait Write {
    fn write(&mut self, bytes: &[u8]) -> Result<usize>;                        // :23
    fn flush(&mut self) -> Result<()>;                                         // :26
    fn write_vectored(&mut self, buffers: &[IoSlice<'_>]) -> Result<usize>;    // :30
    final fn by_ref(&mut self) -> &mut Self;
    fn write_all(&mut self, bytes: &[u8]) -> Result<()>;                       // :42  WriteZero "failed to write whole buffer" on Ok(0)
    final fn write_fmt<'a, A: Drop>(&'a mut self, arguments: A) -> Result<()>  // :50  FINAL: impls can't override it (README.md:107)
}
```
Impls: `File` (`fs/file.rt:268`; `flush` is a no-op `Ok(())`, `:283-285`), `Vec<u8>` (`io/output.rt:154`), `&mut [u8]` (`:184`), `VecDeque<u8>`, `&mut W`, `Box<W>`, `Stdout/Stderr/StdoutLock/StderrLock` (`io/streams.rt:114-151`), `BufWriter<W>` (`io/buf_writer.rt:204`), `LineWriter<W>` (`:453`), `Cursor`. `write!(out, ...)`/`writeln!(out, ...)` expand to `out.write_fmt(&pieces!(..))` (`macros.rt:56-64`) and work on any `io::Write` **and** any `fmt::Write` (`String`, `OsString`).

`OpenOptions` (`fs/options.rt:20-123`): `OpenOptions::new()`, `.read(bool)`, `.write(bool)`, `.append(bool)` ("Each write goes to the end of the file. This implies `write`", `:71`), `.truncate(bool)`, `.create(bool)`, `.create_new(bool)`, `.open<P: AsPath + Drop>(&self, path: P) -> io::Result<File>` (`:103`); `use std::os::unix::fs::OpenOptionsExt;` adds `.mode(u32)` and `.custom_flags(i32)` (`os/unix.rt:54-60`). Builders return `&mut OpenOptions`, so chain on a temporary: `OpenOptions::new().append(true).create(true).open(&path)?` (cf. `tests/files/src/main.rt:52`). Invalid combinations are `InvalidInput` errors at `open` (`fs/options.rt:128-142`).

`BufWriter` (`io/buf_writer.rt`): `BufWriter::new(inner: W)` (`:35`), `with_capacity` (`:41`), `into_inner(self) -> Result<W, IntoInnerError<BufWriter<W>>>` ("writes the buffer first", `:84`), `Drop` **flushes** (`:344-355`), so `drop(out)` or scope end is enough (`in_dialect.rs:13-15`: `let mut out = BufWriter::new(File::create("lines")?); writeln!(out, "a\nb")?; drop(out);`). Caveat `README.md:129`: a `BufWriter` kept in a `thread_local!` of the main thread is never flushed.

Write a `Vec<u8>` to a file / append:
```rust
std::fs::write(&path, &png_bytes)?;                                         // create + truncate, takes &Vec<u8>, Vec<u8>, &[u8], &str
let mut f = File::create(&path)?; f.write_all(&png_bytes)?; f.sync_all()?;  // explicit
let mut log = OpenOptions::new().append(true).create(true).open("train.log")?;
writeln!(log, "epoch {epoch} loss {loss:.4}")?;                             // append a line
```
`fs::copy(from, to) -> io::Result<u64>` (`fs/control.rt:118`), `fs::rename(from, to)` (`fs/rename.rt`), `fs::remove_file(path)` (`fs/remove.rt`).

---

## 6. Directories, existence, size, metadata

```rust
pub fn create_dir<P: AsPath + Drop>(path: P) -> io::Result<()>       // fs/tree.rt:26
pub fn create_dir_all<P: AsPath + Drop>(path: P) -> io::Result<()>   // fs/tree.rt:33  (DirBuilder::new().recursive(true).create)
pub fn remove_dir(path) / remove_dir_all(path)                       // fs/tree.rt:108, 118
pub fn exists<P: AsPath + Drop>(path: P) -> io::Result<bool>          // fs/links.rt:79  Ok(false) on NotFound, Err otherwise; broken symlink = false
pub fn metadata<P: AsPath + Drop>(path: P) -> io::Result<Metadata>    // fs/metadata.rt:13  follows links
pub fn symlink_metadata(path) -> io::Result<Metadata>                // fs/links.rt:65
pub fn canonicalize(path) -> io::Result<PathBuf>                     // fs/links.rt:91
pub fn read_dir<P: AsPath + Drop>(path: P) -> io::Result<ReadDir>     // fs/directory.rt:40  "entries other than . and .., in no particular order"
pub fn current_dir() -> io::Result<PathBuf>                          // fs/working.rt:20  (re-exported as std::env::current_dir, env.rt:21)
pub fn set_current_dir<P: AsPath + Drop>(path: P) -> io::Result<()>   // fs/working.rt:42
pub fn current_exe() -> io::Result<PathBuf>                          // fs/working.rt:50
```
`Metadata` (`fs/status.rt:24`): `is_file()` (`:140`), `is_dir()` (`:146`), `len() -> u64` (`:152`), `is_symlink()`, `file_type()`, `permissions()`, `modified()/accessed()/created() -> io::Result<SystemTime>` (`:170-185`); with `use std::os::unix::fs::MetadataExt;`: `dev, ino, mode, size, mtime, mtime_nsec, ctime, ctime_nsec, nlink, uid, gid, …` (`os/unix.rt:62-99`). `Debug` shows only `file_type`, `permissions`, `len` (`:187`).

`ReadDir: Iterator<Item = io::Result<DirEntry>>` (`fs/directory.rt:116-118`); `DirEntry::file_name(&self) -> OsString` (`:160`), `.path(&self) -> PathBuf` (`:165`), `.metadata()` (`:173`), `.file_type()` (`:186`). Only unconfined code can drop a `ReadDir`/`DirEntry` (`README.md:115`). `OsString::into_string(self) -> Result<String, OsString>` (`ffi/os_string.rt:206`), `.as_os_str().to_str() -> Option<&str>` (`:75`), `.as_os_str().to_string_lossy() -> CowStr` (`:84`; `to_str`/`to_string_lossy` are `RefOsStr` methods, reach them through `.as_os_str()`), `.into_vec()` (`:183`).

Example (`tests/files/src/main.rt:20-28, 54-55` and `tests/library/paths/listing.rt`):
```rust
fn count_entries(directory: &str) -> io::Result<usize> {
    let mut count = 0;
    for entry in fs::read_dir(directory)? { if entry?.file_name().len() > 100 { count += 1; } }
    Ok(count)
}
let (file, parent) = (fs::metadata(&path)?, fs::metadata(directory)?);
println!("{} {} {} {:o}", file.is_file(), file.is_dir(), file.len(), file.mode());
```
Size of a file by path: `fs::metadata(&path)?.len()`; by handle: `file.metadata()?.len()` (`in_dialect.rs:23`). Existence: `fs::exists(&path)?` or `RefPath::new(&path).exists()` (`path/queries.rt:40`, swallows errors as `false`).

---

## 7. Standard output and error, buffering

Macros (`library/std/src/macros.rt`): `print!` (`:91`), `println!` (`:96`), `eprint!` (`:101`), `eprintln!` (`:106`), `format!` (`:49`, returns `String`), `write!`/`writeln!` (`:57,62`), `dbg!` (`:112`, prints `expr = value` with `{:#?}` to stderr, "prints no location"), `format_args!` (`:6`). `println!()` with no arguments prints a newline (`to_output_nl!` `()` arm, `:75`). All are in the std prelude (`prelude.rt:13-15`).

Handles (`io/streams.rt:153-154`): `io::stdout() -> Stdout`, `io::stderr() -> Stderr`; `.lock() -> StdoutLock<'static>` (`:61`, re-entrant for the same thread, keeps other threads out); both implement `Write` (`:116-149`) and have an inherent `write_fmt` that holds the lock for the whole print (`:88-100`). `io::write(file: u32, bytes: &[u8]) -> Result<usize, Errno>` and `io::write_all(file: u32, bytes: &[u8]) -> io::Result<()>` (`io.rt:103,134`) write the raw descriptor **bypassing the buffer** (`README.md:106`). `io::read(file: u32, buffer: &mut [u8]) -> Result<usize, Errno>` (`io.rt:84`) "doesn't see what `stdin` has buffered" (`README.md:102`).

**Buffering facts** (`io/shared_stream.rt`, `fmt/printing.rt`, `rt.rt`, `README.md:106`):
- stdout is **line-buffered** (1024-byte buffer, `shared_stream.rt:14`; `split` keeps only the text after the last `\n`, `:202-216`) **only** when the compiler wraps `main` with `enter_main`/`leave_main` (`rt.rt:17-29`), i.e. when `main` is unconfined, has no clause and may panic (`compiler/typeck/src/checker/closures/entry.rt:51-53`). Otherwise prints go straight to `write(2)`.
- stderr is never buffered (`io/streams.rt:4`).
- One `println!` locks the stream once and batches its pieces in 128 bytes (`fmt/printing.rt:16,44-59`); no other thread's text interleaves inside one print.
- The buffer is flushed by: a `\n` in the text, `io::stdout().flush()` (`io/streams.rt:136`), the end of `main` (`leave_main`), `process::exit` (`process.rt:18`), and the printing panics (`rt.rt:44-49`). **Lost** by: `core::process::abort`, `linux::exit_group`, a bad index / overflow panic in a confined context ("Any other abort … loses an unfinished line").
- Demonstration `tests/library/io/standard.rt` → `standard.stdout`: `print!("a"); io::write(1, b"b"); println!();` prints `ba`; `print!("c\nd"); bypass("e"); stdout().flush(); bypass("f\n")` prints `c` then `edf`.
- **So for a progress line without `\n` (e.g. `print!("\repoch {e} step {s}")`) call `io::stdout().flush().unwrap()`**; with `println!` no flush is needed.
- A failed print **aborts** with "failed printing to stdout" (`fmt/printing.rt:73-80`, `shared_stream.rt:307-319`); writing to a closed descriptor (EBADF) is silently treated as success (`shared_stream.rt:292-296`).
- `#[derive(Debug)]` on our types works; `{:?}` on `Vec<f32>` prints `[1.0, 2.5]`.

Hello world in the dialect (`tests/programs/hello/src/main.rt`):
```rust
#![dialect(Rust)]
use std::io::{self, Write};
use std::process::ExitCode;
fn main() -> io::Result<ExitCode> {
    io::stdout().write_all("hello\n".as_bytes())?;
    Ok(ExitCode::SUCCESS)
}
```

---

## 8. Format strings — full Rust grammar is supported

Parser: `compiler/syntax/expand/src/built_in/template.rt` (`read :85`, `text :108-125`, `hole :128-166`, `alignment :180-205`, `count :209-221`, `method :223-239`); `format.rt:4-15` documents the expansion. Supported:
- `{}` Display, `{:?}` Debug, `{:#?}` pretty Debug, positional `{0}`, named `{name}` from arguments **or captured from scope** (`format.rt:188-189`, `tests/first_programs/*`), `{{` / `}}` escapes.
- fill+align `{:>8}` `{:<8}` `{:^4}` `{:*>10}`, sign `{:+}`, alternate `{:#x}` `{:#b}` `{:#o}` `{:#?}`, zero pad `{:05}` `{:08.3}` (sign-aware, `fmt/formatter.rt:133,343`), width `{:8}`, precision `{:.3}`, both `{:>8.2}`, from arguments `{:width$}` `{:.prec$}` `{:1$.2$}` `{:.*}`.
- methods: `x` `X` `o` `b` `e` `E` `p`, and `{:x?}`/`{:X?}` (hex Debug).
- Traits: `Display`/`Debug` for all ints and `f32`/`f64` (`fmt/numbers.rt:93-140`); `Binary/Octal/LowerHex/UpperHex` for all ints incl. `u128/i128` (`:41-43`); `LowerExp/UpperExp` for `f32`/`f64` (`:154`). **No hex/exp for ints' `{:e}`, no `{:x}` for floats.**
- Float rules (`fmt/float.rt:47-63, 86-124`): `{}` = shortest round-trip digits (`1.5`, `0.1`); `{:?}` same but switches to exponent form below 1e-4 / from 1e16, and always keeps a `.0`; `{:.3}` rounds to 3 places (`0.125` → `{:.2}` = `0.12`, ties to even per `places.stdout`); `{:e}` → `1.25e-1`, `{:.2e}` → `+1.25e-1` with `+`; `NaN`, `inf`, `-inf`. Width/zero pad apply (`{:012.1e}` → `00000001.0e0`, `tests/library/formatting/exponents.stdout`).
- Outputs verified in `tests/first_programs/fraction_arithmetic/expected.txt` (`{:.4}` → `2.7179`), `grades` (`{:>8.1}`, `{:<8}`), `bank` (`{:02}`, `{:<8} {:>8}`), `tests/library/formatting/options.stdout` (`[{:<05}] [{:^05}] [{:>05}] [{:^5}] [{:#06x}]` of `7,-7,7,7,255` → `[00007] [-0007] [00007] [  7  ] [0x00ff]`).
- `Formatter` accessors for custom `Display` impls: `fill()`, `align()`, `width()`, `precision()`, `sign_plus()`, `alternate()`, `sign_aware_zero_pad()`, `pad(&str)`, `pad_integral(..)` (`fmt/formatter.rt:113-322`). A `Display` impl writes `fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result` (`tests/first_programs/bank/src/main.rt:14-23`).
- `Duration` has `Debug` only (`fmt.rt:480-487`), shown in the largest fitting unit: `1.5s`, `20ms`, `976.562µs`, `0ns`; `{:.3?}` rounds (`fmt/duration.rt:9-30`). Use `{:?}` or `.as_secs_f64()` with `{:.3}`.
- `format_args!` values can't be stored in a `let` and used later (`README.md:86-89`); `format!` returns a `String` — use that.

---

## 9. Command-line arguments and environment

`library/std/src/env.rt` — "They are in read-only memory from the start, so reading them makes no system call" (`:6`); **no `#[unconfined]` needed** for args/vars (a `#![total]` program reads `var_bytes`, `tests/programs/inputs/variable/src/main.rt`).
```rust
pub fn args() -> Args                                    // :41  first is usually the program path
pub struct Args                                           // :112 derive(Drop)
impl Iterator for Args { type Item = String; fn next(&mut self) -> Option<String> }  // :175-194  PANICS (abort "an argument isn't UTF-8") on non-UTF-8
impl DoubleEndedIterator for Args; impl ExactSizeIterator for Args   // :196, :210 → .len(), .next_back()
impl Args { pub fn next_bytes(&mut self) -> Option<&'static [u8]> }  // :127  never panics, no allocation
pub fn try_args() -> Result<IntoIter<String>, FromUtf8Error>          // :51
pub fn args_os() -> ArgsOs  (Item = OsString)                        // env/strings.rt:16
pub fn var<K: AsOsStr + Drop>(name: K) -> Result<String, VarError>    // :61  VarError::{NotPresent, NotUnicode(OsString)} (:220)
pub fn var_bytes(name: &[u8]) -> Option<&'static [u8]>               // :88
pub fn var_os<K: AsOsStr + Drop>(name: K) -> Option<OsString>         // env/strings.rt:70
pub fn vars() -> Vars (Item = (String, String), panics on non-UTF-8) // env/strings.rt:127 ; vars_os() :80
pub fn temp_dir() -> PathBuf  ($TMPDIR or /tmp)                      // env/strings.rt:158
pub fn home_dir() -> Option<PathBuf>  (#[unconfined], reads /etc/passwd)  // env/strings.rt:168
pub use fs::working::{current_dir, current_exe, set_current_dir};    // env.rt:21
pub mod consts { ARCH = "x86_64", FAMILY = "unix", OS = "linux", DLL_EXTENSION = "so", ... }  // :29-38
```
`AsOsStr` is implemented for `&str`, `String`, `RefOsStr`, `OsString`, `RefPath`, `PathBuf`, `&S` (`ffi/views.rt:19-110`), so `env::var("CUDA_VISIBLE_DEVICES")` and `env::var(&name)` both work (`tests/library/process/variables.rs`). **Nothing sets an environment variable** — there is no `set_var`/`remove_var` (`README.md:117`). `Args::next` may panic on bad UTF-8; `next_bytes` doesn't (`README.md:117`).

Idioms from the repo:
```rust
let arguments: Vec<String> = std::env::args().skip(1).collect();   // tests/files/src/main.rt:78
let directory = arguments[0].as_str();
let word = |at| std::env::args().nth(at).expect(USAGE);            // examples/ray_tracer/demo/src/main.rt:16
let width: u16 = word(3).parse().expect(USAGE);
let mut arguments = env::args().skip(1); let task = arguments.next().unwrap();  // zlib driver
env::set_current_dir(env::args().nth(1).unwrap())?;                // tests/library/paths/listing.rt:29
```
Typical ML CLI: `let epochs: usize = args.get(1).map(|s| s.parse().expect("epochs")).unwrap_or(5);`.

---

## 10. Wall-clock time and sleeping

`library/std/src/time.rt:10-13`: `pub use core::time::{Duration, TryFromFloatSecsError}; pub use instant::Instant; pub use system::{SystemTime, SystemTimeError, UNIX_EPOCH};` — "Reading a clock is a system call, so it needs an unconfined function" (`:4`).

`Instant` (`time/instant.rt`): `Instant::now() -> Instant` (`:18`, **panics/aborts** if Linux refuses), `Instant::try_now() -> io::Result<Instant>` (`:29`), `.elapsed(&self) -> Duration` (`:35`), `.duration_since(&self, earlier) -> Duration` (`:45`, zero if `earlier` is later — saturating), `.checked_duration_since -> Option<Duration>` (`:57`), `Instant - Instant -> Duration` (`:120`), `Instant ± Duration` (`:76-118`). `Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash`. Monotonic (`CLOCK_MONOTONIC`, `time/clock.rt:13,78`).

`SystemTime` (`time/system.rt`): `SystemTime::now()` (`:32`), `.elapsed() -> Result<Duration, SystemTimeError>` (`:41`), `.try_elapsed() -> io::Result<Duration>` (`:54`), `.duration_since(earlier) -> Result<Duration, SystemTimeError>` (`:64`), `UNIX_EPOCH` const (`:12`). Seconds since the epoch for a seed: `SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()` (`tests/library/time/clocks.rt:19`).

`Duration` (`library/core/src/time.rt`, `time/floats.rt`): `Duration::new(secs: u64, nanos: u32)` (`:36`), `from_secs/from_millis/from_micros/from_nanos(u64)` (`:78-99`), `from_hours/from_mins`, `as_secs() -> u64` (`:115`), `as_millis/as_micros/as_nanos() -> u128` (`:122-136`), `subsec_millis/micros/nanos() -> u32` (`:143-157`), `is_zero`, `checked_*`, `saturating_*`, `abs_diff`; floats: `from_secs_f64(f64)` (`floats.rt:55`), `as_secs_f64(&self) -> f64` (`:62`), `as_secs_f32` (`:111`), `from_secs_f32` (`:104`), `try_from_secs_f64 -> Result<_, TryFromFloatSecsError>` (`:36`), `mul_f64/div_f64/div_duration_f64` (`:83-97`). Operators `+ - * /` with `u32` (`core/src/time/operators.rt`). `Duration::ZERO` exists (`time/instant.rt:54`).

`thread::sleep(duration: Duration)` (`thread/sleeping.rt:15`, aborts if refused), `thread::try_sleep(duration) -> io::Result<()>` (`:25`), re-exported at `thread.rt:28`.

Timing idiom (`tests/library/time/clocks.rt:10-14`, `examples/zlib/benchmark/drivers/rattle/src/main.rt:42-48`):
```rust
let start = Instant::now();
train_epoch(..);
let dt = start.elapsed();
println!("epoch {epoch}: {:.2}s ({} ms)", dt.as_secs_f64(), dt.as_millis());
eprintln!("{:?}", dt);          // e.g. 1.5s / 20ms
```

---

## 11. `io::Error`, `ErrorKind`, `?` in main

`io/error.rt`: `pub struct Error(Cause<'static>)` (`:22`); `Error::new<E: Display + Debug + Drop>(kind: ErrorKind, error: E) -> Error` (`:92`, keeps only the **text** — no `get_ref`/`into_inner`, `README.md:105`), `Error::other<E>(error)` (`:113`), `Error::from_raw_os_error(code: i32)` (`:124`), `.kind() -> ErrorKind` (`:155`), `.raw_os_error() -> Option<i32>` (`:166`), `From<ErrorKind> for Error` (`:179`, so `ErrorKind::NotFound.into()`), `Display` prints e.g. `No such file or directory (os error 2)` and `Debug` prints `Os { code: 2, kind: NotFound, message: "..." }` (`tests/files/output`). `io::Result<T> = Result<T, io::Error>` (`io.rt:46`). `ErrorKind` variants (`io/error_kind.rt:13-53`): `NotFound, PermissionDenied, AlreadyExists, WouldBlock, NotADirectory, IsADirectory, DirectoryNotEmpty, InvalidInput, InvalidData, TimedOut, WriteZero, StorageFull, Interrupted, Unsupported, UnexpectedEof, OutOfMemory, Other, Uncategorized, …`. Error texts are LLVM libc's; match on `raw_os_error`, not text (`README.md:104`).

`impl std::error::Error for io::Error {}` (`error.rt:97`) and `impl<E: Error + Drop + 'static> From<E> for Box<dyn Error + Drop>` (`error.rt:191`) → `fn main() -> Result<(), Box<dyn std::error::Error>>` with `?` on `io::Result`, `ParseIntError` etc. works (`tests/first_programs/bank/src/main.rt:69`). `Result<T, E: Debug>` from `main` prints `Error: {e:?}` to stderr and exits 1 (`process.rt:109-124`).

---

## 12. Missing or different versus Rust (traps)

- **No `std::process::Command`**, no spawning, no pipes to children (`README.md:123`). No `set_var`. No `Path`/`OsStr` as unsized types: `RefPath<'_>`, `RefOsStr<'_>`, `AsPath`, `AsOsStr` instead; `PathBuf::display()` exists via `RefPath::display` (`path.rt:103`).
- `File::flush` is a no-op; `File` has no buffering — wrap in `BufWriter` for many small writes (`fs/file.rt:283`).
- `Write::write_fmt` is `final`; `write!` to `Box<dyn Write>` locks stdout per piece (`README.md:107`). Our `Write` impls implement only `write` and `flush` (as in `tests/files/plain/fields.rs:33-41`).
- `env::args()` items are `String` and **abort** on non-UTF-8; `Args::next_bytes()` / `try_args()` are the safe forms.
- `Instant::now`, `SystemTime::now`, `thread::sleep` **abort** if the syscall fails; `try_now/try_elapsed/try_sleep` are the fallible versions (`README.md:119`).
- `Duration` has no `Display`; ints have no `{:e}`; floats have no `{:x}`.
- stdout line-buffering depends on `main` being unmarked; `print!` without newline needs `io::stdout().flush()`; aborts lose the unfinished line.
- `process::exit` drops nothing (no destructors, `BufWriter`s not flushed) but does flush the stdout line buffer.
- `fs::read`/`File::open` take ownership of `P: AsPath + Drop`; passing `path` (a `String`) moves it — pass `&path`.
- `fs::exists` returns `io::Result<bool>`, not `bool`; `RefPath::exists()` returns `bool`.
- `Vec<u8>`'s `Write` is in `io/output.rt:154` — building PNG bytes with `write_all`/`extend_from_slice` both work.
- In a `.rs` file no contracts/attributes like `#[total]` may appear; put proofs-free code there. `main` in a crate root is the entry point even in a library (`README.md:112`).
- `read_dir` yields no `.`/`..`; entries' `file_name()` is an `OsString` → `.into_string().unwrap()` (Result<String, OsString>) or `.as_os_str().to_string_lossy()`.
- Panics print a message **only in an unconfined crate** (`README.md:96`): fine for us, but `#![never_panics]`/`#![total]` crates get silent aborts.

---

## 13. One complete minimal program (Rust dialect, no attributes needed)

Modelled on `tests/files/src/main.rt`, `tests/files/plain/in_dialect.rs`, `tests/library/time/clocks.rt`, `examples/zlib/benchmark/drivers/rattle/src/main.rt`.
```rust
// src/main.rs  (or main.rt starting with #![dialect(Rust)])
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process::ExitCode;
use std::time::Instant;

fn load(path: &str) -> io::Result<Vec<u8>> {
    if !fs::exists(path)? { return Err(io::Error::new(io::ErrorKind::NotFound, format!("missing {path}"))); }
    let size = fs::metadata(path)?.len();
    eprintln!("loading {path} ({size} bytes)");
    fs::read(path)                                   // or File::open(path)?.read_to_end(&mut v)?
}

fn save_png(dir: &str, name: &str, bytes: &[u8]) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = format!("{dir}/{name}");
    let mut out = BufWriter::new(File::create(&path)?);
    out.write_all(bytes)?;
    out.flush()?;                                    // Drop would flush too
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let epochs: usize = args.first().and_then(|s| s.as_str().parse().ok()).unwrap_or(3);
    let data_dir = env::var("MNIST_DIR").unwrap_or_else(|_| String::from("data"));

    let images = match load(&format!("{data_dir}/train-images.bin")) {
        Ok(bytes) => bytes,
        Err(error) => { eprintln!("error: {error}"); return ExitCode::FAILURE; }
    };

    let mut log = OpenOptions::new().append(true).create(true).open("train.log").unwrap();
    let start = Instant::now();
    for epoch in 0..epochs {
        let loss = 1.0_f32 / (epoch as f32 + 1.0);
        print!("\repoch {:>3}/{epochs} loss {loss:8.4} lr {:.1e}", epoch + 1, 1e-3_f64);
        io::stdout().flush().unwrap();              // no '\n', so flush by hand
        writeln!(log, "{epoch},{loss:.6},{:.3}", start.elapsed().as_secs_f64()).unwrap();
    }
    println!();
    println!("{} images, {:?} total, {:#x} bytes", images.len() / 784, start.elapsed(), images.len());

    for entry in fs::read_dir(&data_dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap_or_else(|_| String::from("<non-utf8>"));
        println!("{name:<30} {:>10}", entry.metadata().unwrap().len());
    }
    if let Err(error) = save_png("out", "samples.png", &[0x89, b'P', b'N', b'G']) {
        eprintln!("error: {error:?}");
        std::process::exit(2);
    }
    ExitCode::SUCCESS
}
```
Build: `rattle_binary(name = "demo", srcs = ["src/main.rs"], root = "src/main.rs", deps = ["//library/std"], proved = False)` or `rattle build --unproved`.
