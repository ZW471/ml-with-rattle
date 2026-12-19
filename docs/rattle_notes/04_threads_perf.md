# 04 — Threads, synchronization, and fast code in Rattle

Source checkout: `$RATTLE` (paths below are relative to its `rattle/` folder unless they start with `skills/`). Everything quoted is from source; where a doc and the source disagree, the source is cited.

Assumption for our library: we build **unproved** (`proved = False` / `rattle build --unproved`), mostly in the **Rust dialect** (`#![dialect(Rust)]` or `.rs` files), `o3 = True`, `whole_program = True`.

---

## 0. Which `std::thread` / `std::sync` you get depends on the dialect

- In a `#![dialect(Rust)]` module or a `.rs` file, the names `std::thread` and `std::sync` are **replaced** by `std::lang::rust::{thread, sync}` (`library/std/src/lang/rust.rt:19-26` `pub mod names`, `compiler/resolve/src/names/loose.rt:6,114-116`). These give Rust-shaped APIs: `join()` returns `Result<T, Infallible>`, `lock()` returns `LockResult<..>` (always `Ok`), handles have `thread()`/`is_finished()`, and `std::sync::mpsc` exists.
- The plain-Rattle versions (no `Result` wrappers, no channels, cheaper `spawn`) are still reachable from the dialect as `std::lang::rust::native::thread` and `std::lang::rust::native::sync` (`library/std/src/lang/rust.rt:33-41`). Repo usage: `tests/dialect/threads/src/main.rt:10`, `tests/programs/mutex/src/main.rs:6-7`.
- The dialect's thread module starts with `pub use crate::thread::*;` (`library/std/src/lang/rust/thread.rt:16`), so `thread::join`, `join_with_stack`, `spawn_with_stack`, `spawn_detached`, `available_parallelism`, `sleep`, `yield_now`, `current`, `park`, `thread_local!` are the **same items in both**. Only `spawn`, `JoinHandle`, `Builder`, `scope`, `Scope`, `ScopedJoinHandle` are redefined by the dialect.
- The dialect's `sync.rt` likewise does `pub use crate::sync::*;` and redefines only `Mutex`, `MutexGuard`, `Condvar`, `RwLock`, the lock error types, and adds `pub mod mpsc` (`library/std/src/lang/rust/sync.rt:4-16`). `Arc`, `atomic`, `Barrier`, `Once`, `OnceLock`, `LazyLock` are identical in both.

---

## 1. Plain `std::thread` (file `library/std/src/thread.rt`)

Module doc (lines 4-10): "Starting and joining threads. When Linux refuses one, a `Builder` gives `Err`. Other spawns abort. ... A stack size is in bytes, and 0 means the default. All of it is for calls, since the thread locals and the runtime's own room come on top."

Exact signatures (generic `level l` / `logic l` parameters and the `requires/ensures/total_if/...` clauses are proof machinery; ignore them unproved):

```rattle
// thread.rt:129
pub fn spawn<level l, T, F>(work: F) -> JoinHandle<T>
where F: FnOnce() -> T + Send + 'static, T: Drop + Send + 'static
// thread.rt:159
pub fn spawn_with_stack<level l, T, F>(stack_size: usize, work: F) -> JoinHandle<T>   // same bounds
// thread.rt:50  -- THE fork-join primitive. "Runs `first` on a new thread and `second` on this one, and waits for both. They may borrow."
pub fn join<A, B, First, Second>(first: First, second: Second) -> (A, B)
where A: Send, First: FnOnce() -> A + Send, Second: FnOnce() -> B
// thread.rt:71
pub fn join_with_stack<A, B, First, Second>(stack_size: usize, first: First, second: Second) -> (A, B)
// thread.rt:235, 244
pub fn spawn_detached<F: FnOnce() + Send + 'static>(work: F)
pub fn spawn_detached_with_stack<F: FnOnce() + Send + 'static>(stack_size: usize, work: F)
// thread.rt:40, 45
pub fn panicking() -> bool      // always false: panics abort
pub fn yield_now()
// thread.rt:326, 346, 361
pub struct JoinHandle<T>(Held<T>);
impl<T> JoinHandle<T> { pub fn join(self) -> T }          // returns T directly: no Result, no unwrap
impl<T: Drop> Drop for JoinHandle<T>                        // "This detaches the thread."
```

Re-exports (`thread.rt:21-37`): `Builder`, `Thread, ThreadId, current, park, park_timeout`, `AccessError, LocalKey`, `available_parallelism`, `Deferred, Scope, ScopedJoinHandle, scope`, `sleep, try_sleep`, `thread_local` (macro from `os`).

Notes from source:
- `spawn` aborts (`out_of_memory()`) if Linux refuses the thread (`thread.rt:430-448`); use `Builder` for an `Err`.
- Closures passed to `thread::join` **may borrow** (no `'static`). `spawn` needs `'static`.
- `T: Drop` bound on the result type: in plain Rattle your own structs need `#[derive(Drop)]`; in the dialect every declared type and every type parameter is implicitly `Drop` (`tests/dialect/README.md:43-44`), so `fn elsewhere<T: Send + 'static, F: FnOnce() -> T + Send + 'static>(work: F) -> T { thread::spawn(work).join() }` compiles as-is (`tests/dialect/threads/src/main.rt:12-14`).
- `Builder` (`library/std/src/thread/builder.rt`): `Builder::new()`, `.name(self, String) -> Builder` (ignored: line 22), `.stack_size(self, size: usize) -> Builder`, `#[partial] spawn<level l, F, T>(self, work: F) -> io::Result<JoinHandle<T>> where F: FnOnce() -> T + Send + Drop + 'static, T: Drop + Send + 'static` (line 33), `spawn_scoped<'env, ..>(self, scope: &Scope<'env>, work: F) -> io::Result<ScopedJoinHandle<'env, T>>` (line 55). A refusal is always `io::Error::from_raw_os_error(11)` (`TRY_AGAIN`, lines 9, 88). Example: `library/std/tests/threads/builder/src/lib.rt:11` `Builder::new().spawn(move || bytes)`.
- `Thread`/`current` (`library/third_party/rust/std/src/thread/current.rt`): `pub fn current() -> Thread` (line 74), `Thread::id(&self) -> ThreadId` (37), `name(&self) -> Option<&str>` (41), `unpark(&self)` (49), `pub fn park()` (85), `park_timeout(timeout: Duration)` (93). Plain `JoinHandle` has **no** `thread()`/`is_finished()` (`library/std/README.md:135`).

### Scoped threads (`library/std/src/thread/scoped.rt`)

```rattle
// scoped.rt:20
#[partial] pub fn scope<'env, F, T>(work: F) -> T where F: FnOnce(&Scope<'env>) -> T
// scoped.rt:43  -- ONE lifetime. "They can't borrow the scope itself. The dialect's has a second lifetime for that."
pub struct Scope<'env> { .. }
// scoped.rt:60, 80
#[partial] pub fn spawn<level l, F, T>(&self, work: F) -> ScopedJoinHandle<'env, T>
where F: FnOnce() -> T + Send + 'env, T: Send + Drop + 'env
#[partial] pub fn spawn_with_stack<level l, F, T>(&self, stack_size: usize, work: F) -> ScopedJoinHandle<'env, T>
// scoped.rt:123  -- building block for a pool: a type-erased closure any thread may run
#[partial] pub fn defer<F>(&self, work: F) -> io::Result<Deferred> where F: FnOnce() + Send + 'env
// scoped/handle.rt:22, 28
pub fn is_finished(&self) -> bool
#[partial] pub fn join(self) -> T     // "waits for the thread's closure, but not for its thread locals to be dropped"
// scoped/deferred.rt:15-34: pub struct Deferred { .. }; unsafe impl Send for Deferred; pub fn run(self)
```

Example (`library/std/tests/threads/scoped/src/lib.rt:12-13`): `let worker = scope.spawn(|| 7u32); worker.join()`.
"The end of a scope says nothing of the threads that weren't joined, so work on a slice's chunks is proved over `join`" (`library/std/README.md:130`) — proof-only concern; at run time the scope end waits for all (`wait_for_all`, `scoped.rt:35,300-313`).

### `available_parallelism`, `sleep`, `yield_now`

```rattle
// thread/parallelism.rt:12   (sched_getaffinity; "It doesn't look at a control group's quota.")
#[partial] #[never_panics] #[unconfined] pub fn available_parallelism() -> io::Result<NonZero<usize>>
// NonZero::get:  core/src/num/nonzero.rt:63   pub const fn get(self) -> T
// thread/sleeping.rt:15, 25
#[partial] #[unconfined] pub fn sleep(duration: Duration)             // aborts if Linux refuses nanosleep
#[partial] #[never_panics] #[unconfined] pub fn try_sleep(duration: Duration) -> io::Result<()>
```

`#[unconfined]` = may do IO/syscalls. In a dialect-rooted crate every function without IO clauses is unconfined (`tests/dialect/README.md:67`), so these are callable anywhere there. In plain Rattle a confined (contract-bearing) function cannot call them.

---

## 2. Rust-dialect `std::thread` (`library/std/src/lang/rust/thread.rt`)

"Threads as the dialect has them. They have names, and no levels or contracts. A thread and its handle share the result, and whichever ends last drops it." (lines 4-6)

```rattle
const LEAST_STACK_BYTES: usize = 65536;                          // line 18
pub type Result<T> = core::result::Result<T, Infallible>;      // line 21 "It is always Ok, since a panic aborts."
#[partial] pub fn spawn<F, T>(work: F) -> JoinHandle<T>          // line 24
where F: FnOnce() -> T + Unconditional + Send + 'static, T: Send + Drop + 'static
impl<T: Drop> JoinHandle<T> {
    pub fn thread(&self) -> &Thread                               // 63
    pub fn is_finished(&self) -> bool                             // 68
    #[partial] pub fn join(mut self) -> Result<T>                 // 74 "It also waits for the thread's thread locals to be dropped."
}
impl<T: Drop> Drop for JoinHandle<T>                              // 81 "This detaches the thread, and doesn't wait for it."
pub struct Builder { name: Option<String>, stack_size: usize }    // 96; stack_size(0) = default, else max(size, 64 KiB) (111-114)
#[partial] pub fn spawn<F, T>(self, work: F) -> io::Result<JoinHandle<T>>          // 117
#[partial] pub fn spawn_scoped<'scope, 'env, F, T>(self, scope: &Scope<'scope, 'env>, work: F) -> io::Result<ScopedJoinHandle<'scope, T>>  // 129
#[partial] pub fn scope<'env, F, T>(work: F) -> T                 // 148
where F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T + Unconditional
pub struct Scope<'scope, 'env: 'scope> { .. }                     // 171 (two lifetimes, as Rust)
#[partial] pub fn spawn<F, T>(&self, work: F) -> ScopedJoinHandle<'scope, T>        // 182
where F: FnOnce() -> T + Unconditional + Send + 'scope, T: Send + Drop + 'scope
impl<T: Drop> ScopedJoinHandle<'_, T> { pub fn thread(&self); pub fn is_finished(&self) -> bool; #[partial] pub fn join(self) -> Result<T> }  // 202-215
```

Cost note: the dialect `spawn` wraps plain `spawn` and passes the result through `Arc<Mutex<Option<T>>>` plus a `Thread` (`Arc<State>`) (`Shared`, lines 34-54). So it allocates two `Arc`s and takes a mutex per spawn, and `join` waits for thread-local destructors. For hot fork-join use `thread::join` (unchanged in the dialect) or `std::lang::rust::native::thread::spawn`.

Dialect usage from the repo:
- `tests/dialect/threads/src/main.rt:25-33` (scope + atomics):
  ```rattle
  fn sum(numbers: &[u32]) -> u32 {
      let total = &AtomicU32::new(0);
      thread::scope(|scope| {
          for number in numbers {
              scope.spawn(move || total.fetch_add(*number, Ordering::Relaxed));
          }
      });
      total.load(Ordering::Relaxed)
  }
  ```
- `tests/dialect/generic_threads/src/main.rt:17-23` (one thread per `&mut` element, generic over `F: Fn(&mut T) + Sync`):
  ```rattle
  fn change_all<T: Send, F: Fn(&mut T) + Sync>(items: &mut [T], change: &F) {
      thread::scope(|scope| {
          items.iter_mut().for_each(|item| { scope.spawn(move || change(item)); });
      });
  }
  ```
- `tests/dialect/locals/src/main.rt:33` `let Ok(theirs) = other.join() else { return 1; };` and `tests/dialect/kept_handles/src/main.rs:19,23` `thread::spawn(|| start(1)).join().unwrap();` — `unwrap` is a trait method (`std::rt::Unwrap`, `library/std/src/rt/expect.rt:89-97`) in scope via the unconfined prelude.

---

## 3. Locks and shared state

### `Mutex` (plain; `library/third_party/rust/std/src/sync/mutex.rt`)

```rattle
pub struct Mutex<T, L = Unleveled> { .. }                       // line 27
impl<T> Mutex<T> {
    pub const fn new(value: T) -> Mutex<T>                        // 72
    #[partial] pub fn lock(&self) -> MutexGuard<'_, T>            // 81   -- a guard, no Result
    pub fn into_inner(self) -> T                                  // 60
}
// mutex/at_once.rt:11, 18
pub fn get_mut(&mut self) -> &mut T
pub fn try_lock(&self) -> Result<MutexGuard<'_, T>, TryLockError>   // TryLockError::WouldBlock only
impl<T> MutexGuard<'_, T>: Deref<Target = T> + DerefMut            // 223-240
impl<T> Drop for MutexGuard<'_, T>                                 // 215 unlocks
unsafe impl<T: Send, L: Send + Sync> Sync for Mutex<T, L> {}       // 55
pub const fn with_level(value: T) -> Mutex<T, Leveled>             // 115 (deadlock proofs only); guard.unlock(self) at 205
```
Doc (lines 19-23): "By default it has no level. Then it may deadlock and its holder may do anything." Levels only matter for proofs. "`lock` needs a `Mutex`'s second argument to be known, so it can't be a type parameter, and `Mutex::lock` needs `Mutex::<T>`" (`library/std/README.md:142`).

`Condvar` (`library/std/src/sync/mutex/condvar.rt`): `pub const fn new()` (18), `#[partial] pub fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T>` (28, "may return sooner, so call it in a loop"), `wait_while(&self, guard, condition: F) -> MutexGuard where F: FnMut(&mut T) -> bool + Unconditional + Drop` (40), `notify_one(&self)` (64), `notify_all(&self)` (69), `listen(&self) -> Listener<'_>` (57). No timed wait in plain; the dialect's `Condvar` has timed waits (`library/std/README.md:131,145`).

### Dialect `Mutex` (`library/std/src/lang/rust/sync/mutex.rt`)
`pub struct Mutex<T>(sync::Mutex<T>)`; `lock(&self) -> LockResult<MutexGuard<'_, T>>` (22), `try_lock -> TryLockResult<..>` (32), `get_mut(&mut self) -> LockResult<&mut T>` (39), `into_inner(self) -> LockResult<T>` (43), `is_poisoned() -> false` (47). `type LockResult<T> = Result<T, PoisonError<T>>` (`errors.rt:6`) — never `Err`. So `m.lock().unwrap()` works in the dialect; in plain Rattle write `m.lock()`.

Plain-API example (`tests/programs/mutex/src/main.rs:6-14,35-37`, a `.rs` file importing the native API):
```rust
use std::lang::rust::native::sync::{Arc, Mutex, MutexGuard};
use std::lang::rust::native::thread;
fn add(count: &Mutex<u32>) -> u32 { let mut guard = count.lock(); *guard += 1; drop(guard); *count.lock() }
let count = Arc::new(Mutex::new(0)); let other = count.clone();
thread::join(move || add_often(&other), || add_often(&count));
```

### `RwLock`, `Once`, `OnceLock`, `LazyLock`, `Barrier`
- `RwLock<T>` (`library/third_party/rust/std/src/sync/rw_lock.rt`): `const fn new` (62), `read(&self) -> RwLockReadGuard<'_, T>` (71), `write(&self) -> RwLockWriteGuard<'_, T>` (84), `try_read`/`try_write -> Result<.., TryLockError>` (96, 100), `into_inner` (46), `get_mut` (56). Guards have no `unlock`.
- `Once` (`library/third_party/rust/std/src/sync/once.rt`): `const fn new()` (25), `call_once<F: FnOnce() + Unconditional + Drop>(&self, work: F)` (37).
- `OnceLock<T>` (`library/third_party/once_cell/std/src/sync/once_lock.rt`): `const fn new()` (27), `set(&self, T) -> Result<(), T>` (33), `get(&self) -> Option<&T>` (78), `get_or_init<F: FnOnce() -> T + Unconditional + Drop>(&self, init: F) -> &T` (85), `wait(&self) -> &T` (110), `take`, `into_inner`, `get_mut`.
- `LazyLock<T, F = fn() -> T>`: `const fn new(init: F)` (17), `LazyLock::force(this) -> &T` (26). "keeps its closure beside the value, so it is larger than it need be" (`std/README.md:138`).
- `Barrier` (`library/std/src/sync/barrier.rt`, itself written in `#![dialect(Rust)]`): `pub const fn new(threads: usize) -> Barrier` (21), `#[partial] pub fn wait(&self) -> BarrierWaitResult` (26), `is_leader(&self) -> bool` (65). Reusable at once.
- Statics: `static TOTAL: AtomicU8 = AtomicU8::new(28); static CALLS: Mutex<u8> = Mutex::new(0); static START: Once = Once::new(); static NAME: OnceLock<String> = OnceLock::new();` (`tests/dialect/shared_statics/src/main.rt:13-17`) — **that crate sets `const_eval = True`** in its BUILD; the GUIDE says a crate with `thread_local!` or a static that "calls into the library, like `AtomicUsize::new(0)`" needs `const_eval = True` (`docs/GUIDE.md:28`). No `static mut` exists (`docs/GUIDE.md:277`).

### `Arc` (`library/third_party/rust/std/src/sync/arc.rt`)
```rattle
pub struct Arc<T>(NonNull<ArcInner<T>>);                       // 30
unsafe impl<T: Send + Sync> Send for Arc<T> {}  unsafe impl<T: Send + Sync> Sync for Arc<T> {}   // 46-47
pub fn new(value: T) -> Arc<T>                                  // 50
pub fn into_inner(this: Arc<T>) -> Option<T>                    // 63
pub fn try_unwrap(this: Arc<T>) -> Result<T, Arc<T>>            // 80
pub fn get_mut(this: &mut Arc<T>) -> Option<&mut T>             // 96
pub fn make_mut(this: &mut Arc<T>) -> &mut T where T: Clone + Drop   // 133
pub fn unwrap_or_clone(this: Arc<T>) -> T                       // 154
impl<T> Clone / Deref<Target = T> / AsRef<T>                    // 195-232
// arc/weak.rt: downgrade(this) -> Weak<T> (29), strong_count(this) -> usize (33), weak_count (37), as_ptr (41), ptr_eq(this, other) -> bool (45); Weak::upgrade(&self) -> Option<Arc<T>> (85)
```
"A full count in an `Arc` aborts ... There is no `new_cyclic` or `increment_strong_count`" (`std/README.md:75`). `Rc<T>` (`library/std/src/rc.rt:33-135`) has the same shape (`new`, `into_inner`, `try_unwrap`, `get_mut`, `make_mut`, `unwrap_or_clone`). `RefCell` (`library/third_party/rust/core/src/cell/ref_cell.rt`): `borrow(&self) -> Ref<'_, T>` (79), `borrow_mut(&self) -> RefMut<'_, T>` (90), `try_borrow`/`try_borrow_mut -> Result` (58, 68), `replace`, `replace_with`, `take`, `get_mut`, `into_inner`. `Cell<T>`: `get`, `set`, `replace`, `take`, `update<F: FnOnce(T) -> T + Unconditional>`, `from_mut` (`core/src/cell/plain_cell.rt:28-98`). Example `Arc` across `thread::join`: `library/std/tests/threads/arc/src/lib.rt:20-27`.

### Atomics (`library/core/src/sync/atomic.rt`, `atomic/plain.rt`, `atomic/updates.rt`)
```rattle
pub struct Atomic<T>(UnsafeCell<T>);                                   // plain.rt:30; Send + Sync for all T (38-40)
pub type AtomicBool = Atomic<bool>; AtomicU8..AtomicU64, AtomicUsize, AtomicI8..AtomicIsize, AtomicPtr<T> = Atomic<*mut T>   // 12-23
pub enum Ordering { Relaxed, Release, Acquire, AcqRel, SeqCst }        // atomic.rt:16
// "Every read acquires and every write releases, so only `SeqCst` differs from the rest." (atomic.rt:12)
pub fn fence(order: Ordering)          // only SeqCst does anything (atomic.rt:26)
pub const fn new(value: T) -> Self                                      // plain.rt:69
pub fn get_mut(&mut self) -> &mut T                                     // 76
pub fn load(&self, order: Ordering) -> T                                // 81
pub fn store(&self, value: T, order: Ordering)                          // 92
pub fn swap(&self, value: T, order: Ordering) -> T                      // 103
pub fn fetch_add(&self, amount: T, order: Ordering) -> T                // 135 (ints only; wraps)
pub fn fetch_sub(&self, amount: T, order: Ordering) -> T                // updates.rt:216
pub fn compare_exchange(&self, current, new, success, failure) -> Result<T, T>   // updates.rt:159 (ints/bool), 102 (ptr)
pub fn compare_exchange_weak(..) -> Result<T, T>                        // updates.rt:19 "It never fails spuriously."
#[partial] pub fn fetch_and/fetch_nand/fetch_or/fetch_xor/fetch_max/fetch_min(&self, operand, order) -> T   // 181-211: CAS retry loops, not single instructions
#[partial] pub fn fetch_update<F: FnMut(T) -> Option<T> + Unconditional + Drop>(&self, set_order, fetch_order, update: F) -> Result<T, T>  // 31
pub fn into_inner(self) -> T                                            // plain.rt:56
```
There is **no `AtomicF32`/`AtomicF64`** (the `operations!` macro at `plain.rt:128` covers ints, `bool`, `*mut T` only). Dekker-style code needs `SeqCst` on both sides (`tests/programs/dekker/src/main.rt:56-66`).

### Channels — dialect only (`library/std/src/lang/rust/sync/mpsc.rt`)
```rattle
pub fn channel<T>() -> (Sender<T>, Receiver<T>)                       // 19 "senders never wait"
pub fn sync_channel<T>(bound: usize) -> (SyncSender<T>, Receiver<T>)  // 25; bound 0 = rendezvous
Sender::send(&self, message: T) -> Result<(), SendError<T>>           // 42; Sender: Clone
SyncSender::send / try_send(&self, T) -> Result<(), TrySendError<T>>  // 59, 64
Receiver::recv(&self) -> Result<T, RecvError>                         // 96
Receiver::try_recv(&self) -> Result<T, TryRecvError>                  // 107
#[unconfined] Receiver::recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError>   // 117
Receiver::iter(&self) -> Iter<'_, T>; try_iter(&self)                 // 139, 144
```
"A channel is a queue under a mutex, so even `try_send` and `try_recv` may wait briefly for another thread" (`std/README.md:146`). `Receiver` holds a `RefCell<VecDeque<T>>` batch (line 90): not `Sync`. Plain Rattle has **no** channel (`std/README.md:146` "Only the dialect has `sync::mpsc`").

### `Send`/`Sync`/`Unconditional`
- `pub unsafe trait Send {}` / `pub unsafe trait Sync {}` are lang items (`library/core/src/marker.rt:13-19`). Ordinary structs get them structurally (the dialect tests above spawn closures capturing `&AtomicU32`, `Arc`, `&mut [T]` with no impls). A type holding raw pointers / `PhantomData<*mut X>` / an `impl Owns` must write `unsafe impl Send for X {}` (`tests/programs/counter/src/counters.rt:18,29,72`).
- `Unconditional` (`core/src/marker.rt:69`): a closure "that can always be called" (no `requires`). Dialect `F: Fn()` bounds get `+ Unconditional` implicitly (`tests/dialect/README.md:50`); plain generic code that calls an `F` without wanting a proof goal writes `F: FnOnce() + Unconditional`.

---

## 4. Thread-local storage (`library/std/src/thread/local_key.rt`)

```rattle
thread_local! { static STEP: u32 = 2; static DEPTH: Cell<u32> = Cell::new(..); static OWNERS: RefCell<Vec<Arc<u32>>> = RefCell::new(Vec::new()); }   // tests/dialect/locals/src/main.rt:12-16
// expands to: const NAME: LocalKey<T, NAME::__LocalKey> = LocalKey::new();  (local_key.rt:48-49) -- the key owns a module named NAME
impl<T: Drop, D> LocalKey<T, D> {
    #[partial] pub fn with<F: FnOnce(&T) -> R + Unconditional, R>(&self, borrower: F) -> R        // 133
    #[partial] #[never_panics] pub fn try_with<F: FnOnce(&T) -> R + Unconditional + Drop, R>(&self, borrower: F) -> Result<R, AccessError>  // 145
}
impl LocalKey<Cell<T>, D>    { get() -> T where T: Copy (182); set(value) (192); replace(value) -> T (203); take() -> T where T: Default (209) }
impl LocalKey<RefCell<T>, D> { with_borrow(f) (220); with_borrow_mut(f) (226); set (233); replace (244); take (250) }
// `static NAME: T = const { .. };` form at local_key.rt:38
```
Rules: crate needs `const_eval = True` (`docs/GUIDE.md:28`; `tests/dialect/locals/BUILD.bazel`). "A `thread_local!`'s first value, even a `const` one, is moved through the stack at its first use. That takes up to 16 times its size with the baseline generator, so put a large one in a `Box`" (`std/README.md:128`). "The main thread never drops its values" (`std/README.md:129`; `library/os/README.md:8`). Destructor order via `#[uses(path)]` before the `static` (`local_key.rt:15-21`). A module/type can't share a key's name (`tests/dialect/README.md:236`).

---

## 5. Stack sizes

- Spawn-time size: `spawn_with_stack(bytes, ..)`, `join_with_stack(bytes, ..)`, `spawn_detached_with_stack`, `Builder::stack_size(bytes)`; "0 means the default, which `ulimit -s` sets. All of it is for calls, since the thread locals and the runtime's own room come on top" (`std/README.md:127`). Dialect `Builder` raises nonzero sizes to at least 64 KiB (`lang/rust/thread.rt:18,111-114`).
- Main thread: claims Linux's stack down to `RLIMIT_STACK` (`compiler/backend/runtime/src/launch.rt:4-7`). `DEFAULT_STACK_BYTES = 8 << 20` is "the default for a compiled program's stack when `ulimit -s` is unlimited, or more than Linux gives" (`compiler/limits/src/lib.rt:125-126`); `rattle_binary(stack_size = N)` sets "The stack size to use when `ulimit -s` is too large" (`bazel/rules.bzl:339,463`).
- Examples: `thread::spawn_with_stack(16 << 20, || use_stack(3000)).join()` (`tests/ffi/threads/src/main.rt:25`); `thread::join_with_stack(128 << 20, || descend(600_000, 7), || {})` (`library/std/tests/threads/deep_join/src/main.rt:23-29`). That FFI test spawns 2,000 threads under `ulimit -s 8192 -v 4194304` (BUILD `ulimits`) with the comment "The test has 4 GiB of addresses, and these regions take 18" (line 31).
- Stack overflow "silently kills the process with `SIGTRAP`" (`docs/GUIDE.md:236`). "A specialized function's frame has room for all its branches, so deep recursion may need more stack than with the baseline generator" (`compiler/backend/README.md:60`). "A join may return before its thread has given up its stack, so a `ulimit -v` with room for just one stack can refuse the next spawn" (`std/README.md:134`).
- Generic-code tables reserve 256 MiB of address space (`DEFAULT_TABLE_SPACE_BYTES`, `limits/src/lib.rt:129`; `rattle_binary(table_space = ..)`); "Tables are never freed" (`docs/REFERENCE.md:444`).

---

## 6. Timing (`library/std/src/time.rt`, `time/instant.rt`, `library/core/src/time.rt`)

"Reading a clock is a system call, so it needs an unconfined function or `io` clauses" (`time.rt:4`).
```rattle
pub use core::time::{Duration, TryFromFloatSecsError}; pub use instant::Instant; pub use system::{SystemTime, SystemTimeError, UNIX_EPOCH};   // time.rt:10-13
#[partial] #[unconfined] pub fn now() -> Instant                        // instant.rt:18 (CLOCK_MONOTONIC; aborts if refused)
#[partial] #[never_panics] #[unconfined] pub fn try_now() -> io::Result<Instant>   // 29
#[partial] #[unconfined] pub fn elapsed(&self) -> Duration              // 35
pub fn duration_since(&self, earlier: Instant) -> Duration              // 45 "It is zero if `earlier` is later."
pub fn checked_duration_since(&self, earlier: Instant) -> Option<Duration>   // 57
impl Sub for Instant { type Output = Duration }  impl Add<Duration> / Sub<Duration> / AddAssign / SubAssign   // 76-128
// Duration (core/src/time.rt): ZERO, MAX (32-33); new(secs, nanos) (36); from_hours/mins/secs/millis/micros/nanos (57-103);
//   as_secs -> u64 (115); as_millis/as_micros/as_nanos -> u128 (122-139); subsec_millis/micros/nanos -> u32 (143-160);
//   checked_add/sub/mul/div, saturating_add/sub/mul, abs_diff (166-249)
// time/floats.rt: from_secs_f64 (55), as_secs_f64 (62), mul_f64 (83), div_f64 (90), div_duration_f64 (97), from_secs_f32 (104), as_secs_f32 (111), try_from_secs_f64 (36)
```
Measuring pattern: `let start = Instant::now(); ...; let dt = start.elapsed(); println!("{} ms", dt.as_secs_f64() * 1e3);` (`Instant` is `Debug`; the std README says a `Duration`'s `{:?}` text is unspecified by contract, so print numbers via `as_secs_f64`/`as_millis`). Keep results alive with `std::hint::black_box(value)` (`library/core/src/hint.rt:10`, "An optimizer keeps the work that gives the value"). `hint::spin_loop()` at line 17.

---

## 7. Splitting work across threads

### Slice API (receiver is the two-word slice struct; call as in Rust)
```rattle
pub const fn split_at(self, middle: usize) -> (&'a [T], &'a [T])                 // core/src/slice.rt:94 (shared), 292
pub const fn split_at_mut(self, middle: usize) -> (&'a mut [T], &'a mut [T])     // slice.rt:148, 329
pub fn split_at_mut_checked(self, middle: usize) -> Option<(&'a mut [T], &'a mut [T])>   // slice/parts.rt:131
pub fn split_first_mut(self) -> Option<(&'a mut T, &'a mut [T])>                 // parts.rt:143
pub fn chunks(self, size: usize) -> Chunks<'a, T>                                // slice/iter.rt:32
pub fn chunks_mut(self, size: usize) -> ChunksMut<'a, T>                         // parts.rt:109
pub fn chunks_exact(self, size) / chunks_exact_mut(self, size)                   // parts.rt:60, 118
pub fn as_chunks<const N: usize>(self) -> (&'a [[T; N]], &'a [T]); as_chunks_mut  // slice/nested.rt:35, 68
pub fn iter_mut(self) -> IterMut<'a, T>                                          // iter.rt:42
pub fn swap(self, one: usize, other: usize); copy_from_slice(self, source: &[T]); fill(self, value: T)   // slice/edit.rt:13, 49, 64
```
In plain Rattle `split_at(_mut)` carries a `requires` (middle ≤ len); the dialect substitutes "A second version of the method, with no precondition" that panics (`tests/dialect/README.md:56`).

### Pattern A — recursive fork-join with `thread::join` (works in both dialects; what the repo recommends: "`std::thread::join` over disjoint slices costs few proof lines", `skills/rattle/references/large.md:12`)

From `examples/chunks/src/lib.rt:26-52` (contract clauses removed):
```rattle
fn between<T: Send, F: Fn(usize, &mut [T]) + Sync>(first: usize, end: usize, items: &mut [T], size: usize, work: &F) {
    let half = (end - first) / 2;
    if half == 0 { return work(first, items); }
    let middle = first + half;
    let (front, back) = items.split_at_mut(half * size);
    thread::join(
        move || between(first, middle, front, size, work),
        move || between(middle, end, back, size, work),
    );
}
```
Ray tracer variants: `examples/ray_tracer/fast/src/plan.rt:91-104` only forks when both halves are big enough (`let is_shared = self.cuts > 0 && left.len().min(right.len()) > self.worth_a_thread;`), else recurses serially; `fast/src/world.rt:35-39` runs two independent builds in parallel; `fast/src/threads.rt:14-48` peels a band of pixels per `join` with `const THREADS: u32 = 256; // Many more than there are cores, so that the scheduler evens out the load.`

**Worked example for our library — parallel loop over rows of a row-major matrix (dialect; `out = a · b`, `a` is n×k, `b` is k×m):**
```rust
use std::thread;   // dialect: `join` and `available_parallelism` come through `pub use crate::thread::*`

fn rows_serial(out: &mut [f32], a: &[f32], b: &[f32], k: usize, m: usize) {
    let n = out.len() / m;
    for i in 0..n {
        let (row_a, row_out) = (&a[i * k..(i + 1) * k], &mut out[i * m..(i + 1) * m]);
        row_out.fill(0.0);
        for p in 0..k {
            let s = row_a[p];
            let b_row = &b[p * m..(p + 1) * m];
            for j in 0..m { row_out[j] += s * b_row[j]; }
        }
    }
}

/// Splits the rows in halves until `threads` is 1; each half borrows disjoint slices.
fn rows_parallel(out: &mut [f32], a: &[f32], b: &[f32], k: usize, m: usize, threads: usize) {
    let n = out.len() / m;
    if threads <= 1 || n < 2 { return rows_serial(out, a, b, k, m); }
    let half = n / 2;
    let (top, bottom) = out.split_at_mut(half * m);
    let (a_top, a_bottom) = a.split_at(half * k);
    thread::join(
        move || rows_parallel(top, a_top, b, k, m, threads / 2),
        move || rows_parallel(bottom, a_bottom, b, k, m, threads - threads / 2),
    );
}

fn matmul(out: &mut [f32], a: &[f32], b: &[f32], k: usize, m: usize) {
    let threads = thread::available_parallelism().map(|t| t.get()).unwrap_or(1);
    rows_parallel(out, a, b, k, m, threads);
}
```

### Pattern B — scoped threads over `chunks_mut` (dialect; adapted from `tests/dialect/generic_threads/src/main.rt:17-23`)
```rust
fn for_each_row_block(out: &mut [f32], a: &[f32], b: &[f32], k: usize, m: usize, threads: usize) {
    let n = out.len() / m;
    let rows_per = (n + threads - 1) / threads;
    thread::scope(|scope| {
        for (out_block, a_block) in out.chunks_mut(rows_per * m).zip(a.chunks(rows_per * k)) {
            scope.spawn(move || rows_serial(out_block, a_block, b, k, m));
        }
    });
}
```
Shared read-only data (`b`, model weights) is just a `&[f32]`; shared counters are `&AtomicUsize` captured by reference as in `tests/dialect/threads/src/main.rt:26-29`. There is **no thread pool / rayon in std**; options are (a) fork-join per op (the ray tracer spawns up to 256 threads per frame), or (b) a hand-rolled pool from persistent threads + `sync_channel` (dialect) or `Scope::defer`'s `Deferred` (plain). Spawn cost: a `clone` syscall plus three small heap blocks per thread (`thread.rt:464-471`); at exit the thread runs thread-local destructors and abandons its heap segments, and frees into an ended thread's pages are "up to 2.3 times" slower (`library/heap/README.md`, Limits). So keep spawns per op in the tens, not thousands.

---

## 8. Performance: what makes Rattle code fast or slow

### Build presets (`compiler/backend/README.md:5-9,29,52-56,64-70`; `bazel/rules.bzl:10-13,310-317`)
| Preset | How | Speed |
|---|---|---|
| `--baseline` / `baseline = True` | one copy of each generic function, dictionary-passed, one-pass codegen | "its code is slow" — compiler testing only |
| dev (default) | `quick-specialize` with *fuel* + `codegen/quick` (registers) | OK for iterating |
| `o3 = True` | `passes/optimize` in rounds + optimizing codegen "through two more IRs" | release |
| `whole_program = True` (needs `o3`) | all crates optimized as one; "only what `main` and the statics reach is compiled" | best; any edit redoes the whole step |
Also: `fallback = False` (fail instead of retrying with fewer optimizations; `demo/BUILD.bazel`), `profile = "file.txt"` (PGO, but "There is no tool yet that makes a profile of your own program"), `threads = N` per compile step (default 1; `rules.bzl:297`), `--//bazel:max_type_depth`. "An unproved binary links the standard library's code at O3, whatever the level of its own" (`rules.bzl:10`). CLI: `rattle build --unproved [-O3 [--whole-program]] [--baseline] [--notes] [--threads N] --crate-name app --output app core=core.rti ... app=main.rt,core,std` (`backend/README.md:49`, `README.md:44-49`, `compiler/cli/src/arguments.rt:316-318,610-618,782`). `program_test(optimize_too = True)` in tests builds `.o3` and `.o3_crates` twins (`tests/defs.bzl:136-139`).

### Generics are shared unless specialized
"The compiler is free to compile a generic function just once and pass in its types' sizes and methods at run time, similar to Swift ... monomorphization is just an optimization" (`docs/GUIDE.md:238-240`). O3: "Shared generic code is left as it is, so specializing is never required. Polymorphic recursion, types that are too large, and whatever the budget doesn't reach all call the shared code" (`compiler/backend/passes/optimize/README.md:11`). "A generic method that is called through a `dyn` stays shared" (`backend/README.md:54`). Dev fuel: "A fuel of N gives each function that isn't generic N times its own size to spend ... With no fuel, no function is changed" (`passes/quick-specialize/README.md:22`). **Implication:** hot kernels should be concrete (`f32`, fixed `Simd<f32, 8>`), not deep generic towers, and not called through `dyn`.

### Inlining attributes
`#[inline]` → `Inline::Hint`, `#[inline(always)]` → `Always`, `#[inline(never)]` → `Never`, plus `#[cold]` (`compiler/resolve/src/attributes.rt:391-407`; enum at `compiler/types/src/item/signature.rt:149`). O3 `inline` pass: "Those that ask always to be inlined, and small ones that step a loop's variable, may add eight times the caller's size, on top of its fuel. A large one stays a call on a way that seldom runs" (`optimize/README.md` Passes table). At O3 the build prints a note for "each `#[inline(always)]` function outside the standard library that a loop still calls" and "each function that a pass gives up on" (`backend/README.md:66`; `--notes`). Cross-crate: `rattle export` "keeps the generic and the inline bodies that another crate can reach" (`backend/README.md:41`). Repo practice: tiny SIMD wrappers are `#[inline(always)]` (`examples/ray_tracer/lanes/src/floats.rt:28-45`); big cold helpers `#[inline(never)]` (`fast/src/cuts.rt:177`). The heap deliberately keeps `allocate`/`deallocate` non-inline (`library/heap/src/alloc.rt:48,57`).

### What large.md says (`skills/rattle/references/large.md`)
- Step 2: "Add a second `rattle_binary` for this, with `proved = False`, `o3 = True` and `whole_program = True`. ... Such a build checks no index or overflow." (True for plain Rattle; dialect code keeps run-time bounds/overflow checks, see below.)
- Step 6: "Write small functions with named clauses, since `#[inline(always)]` usually removes the call. Put wide loads, stores and lane types in one small crate."
- Step 8: "Look for speed in this order: algorithm and data layout, allocation, branches, SIMD, threads, assembly. Measure each trick alone, and drop what is within noise."
- Step 9: "Read O3's notes and the disassembly. A function that O3 declines isn't optimized, and only a note says so. Keep a hot loop in a function of its own, move cold paths out, and copy fields to locals. On `Simd`, casts from or to floats, integer division, and swizzles whose indices aren't literals go a lane at a time."
- Step 11: `asm fn` last, "for whole loops. It is never inlined".

### Bounds checks, overflow, indexing
- Plain Rattle: `a[i]`, `a + b`, `as`, float ops are **proof obligations with no run-time check** (`docs/GUIDE.md:197-211`). Unproved plain code therefore has zero checks (and is memory-unsafe if wrong).
- Dialect: `checked_operations` inserts "A check that aborts, and then the plain operation" for `a + b`, `a[i]`, `&s[i..j]` (`tests/dialect/README.md:54-56`). Casts truncate/saturate; floats may be NaN. So dialect inner loops pay a bounds check per index; prefer slicing a row once (`let row = &a[i*k..(i+1)*k]`) and iterating that, or `chunks_exact(k)`, or `Simd::from_slice`/`copy_to_slice` on 8-wide pieces.
- Iterators vs index loops: `promote` keeps "An array of more than four elements, or of one word, that a variable indexes" in memory (`optimize/README.md` Passes); `pick` lets `promote` "take an iterator over an array". For proofs the skill prefers `for` loops and indices (`skills/rattle/SKILL.md:216`), but unproved O3 handles iterator chains; measure.
- `promote`/`split` copy struct fields into locals only under heuristics — "copy fields to locals" by hand in hot loops (large.md step 9).

### SIMD (`library/core/src/simd.rt`, `docs/GUIDE.md:260-262`, `docs/REFERENCE.md:465-475`)
```rattle
pub struct Simd<T: SimdElement, const N: usize> where LaneCount<N>: SupportedLaneCount;   // simd.rt:38; N a power of two up to 64; "aligned to its size"
use std::simd::prelude::*;        // aliases f32x4/f32x8/f32x16.., SimdFloat, SimdInt, SimdUint, SimdOrd, Mask, Select, simd_swizzle   (simd/prelude.rt)
use std::simd::StdFloat;          // mul_add, sqrt, floor, ceil, trunc, round, exp, exp2, ln, log2, log10, sin, cos   (simd/num.rt:133-184)
Simd::splat(value) (vector.rt:70); from_array / to_array (77, 84); as_array(&self) -> &[T; N] / as_mut_array (views.rt:16, 23)
pub fn from_slice(slice: &[T]) -> Self      // vector.rt:92 "Loads the slice's first N elements"; aborts if shorter
pub fn copy_to_slice(self, slice: &mut [T]) // vector.rt:104 "Stores over the slice's first N elements"
load_or(slice, or) (memory.rt:14); load_select(slice, mask, or) (32); store_select(self, slice, mask) (46); gather_or(slice, indices: Simd<usize, N>, or) (65)
SimdFloat: abs, is_nan, simd_min, simd_max, reduce_sum, reduce_product   (num.rt:100-131)
```
Operators (`+ - * /`) are lane-wise with no proof obligations; NaN allowed. Slow (lane-at-a-time): float↔int casts, integer `/` `%`, swizzles with non-literal indices (`REFERENCE.md:469-471`). The ray tracer wraps `f32x8` in `#[derive(Clone, Copy)] pub struct Floats(pub(crate) f32x8)` with `#[inline(always)]` accessors and picks `LANES = 8` for AVX2 via a tiny `width` crate (`examples/ray_tracer/avx2/width/src/lib.rt:8`). `RuntimeConfig` has a `uses_avx512: false` default (`compiler/backend/runtime/src/config.rt:50`); whether 16-wide `f32x16` becomes zmm code is not documented in what was read. Test usage: `tests/library/simd/floats.rt` (dialect, `use std::simd::prelude::*; use std::simd::{Elementary, StdFloat};`).

### Allocation and the heap (`library/heap/README.md`, `heap/src/alloc.rt`, `heap/src/size.rt`)
- `Heap` is a mimalloc-derived allocator: "a heap for each thread, from which any thread may free". Small blocks (size ≤ `MAX_BLOCK = 258048` bytes and align ≤ 4096, `alloc.rt:21-22`) come from per-thread bins with no system call; larger blocks get their own pages via `map_pages` (mmap) in multiples of `MAPPING_UNIT = 512 KiB` (`size.rt:23`), 64-byte aligned (`USUAL_ALIGN`, `alloc.rt:36`). Segments are 2 MiB (`size.rt:7`), may use huge pages.
- Large freed blocks are cached: "Freed ones of up to 64 MiB stay resident for reuse, at most 880 MiB" (heap README, Big ideas); "It keeps 16 freed large blocks of each doubling of size below 8 MiB, and one or two above that" (Limits). Zeroed requests over `MAX_CLEARED = 4 MiB` always get fresh pages (`alloc.rt:24`, `vec/zeroed.rt:21`: "each of which takes no memory until it is touched").
- **No maximum heap size** besides the host (`ulimit -v`, RAM); "It never aborts for lack of memory. ... Then it gives null" (heap README Limits) — but `Vec::push`/`Box::new` abort on `Err`; `try_reserve` (`alloc/src/vec/editing.rt:56`) and `try_push` return errors. "Elements of no size have a capacity too, and more than `isize::MAX` of them abort" (`std/README.md:155`); `reserve` ensures `2 * (len + additional) < 2^usize_bits`. So a `Vec<f32>` of several hundred MB is one mmap'd block and fine; Linux's ~65,000-mapping limit only bites if you hold tens of thousands of large blocks (heap README Limits).
- APIs for big buffers: `Vec::zeroed(len: usize) -> Vec<T> where T: Zeroable` (`alloc/src/vec/zeroed.rt:22`; `f32`/`f64`/ints/`bool` implement `Zeroable`, lines 43-211) — preferred for large f32 tensors; `vec![0.0; n]` goes through `from_elem<T: Clone + Drop>(value, len)` (`third_party/rust/alloc/src/vec.rt:783`) and "writes each element unless the zero is a literal number ... Then it asks for zeros" (`std/README.md:167`); `Vec::with_capacity(n)` (via `with_capacity_in`, `vec.rt:149`); `extend_from_copies(&[T])` for `Copy` elements that never calls `clone` (`alloc/src/vec/copying.rt:34`); `resize(len, value)` (`editing.rt:290`); `leak(self) -> &'a mut [T]` (`growing.rt:106`). Growth: `push` doubles (4/8 initial) (`std/README.md:155`).
- Costs to avoid in hot paths: allocating per op (each large block is an mmap unless a kept block fits), `collect`/`from_iter` ("fill a new buffer, even from a `Vec`'s `into_iter`", `std/README.md:157`), `format!`, `Arc` churn across threads (every count step is SeqCst, `arc.rt:106-107`). Preallocate activations/gradients once and reuse; use `Vec::zeroed` for parameter buffers.

### Misc perf facts
- Panics abort (`SIGILL`), no unwinding, no poisoning, no `catch_unwind` (`docs/GUIDE.md:234-236`). A `Mutex` therefore has no poison path.
- `Relaxed` costs the same as acquire/release; only `SeqCst` adds fences (`atomic.rt:12`). Prefer `Relaxed` for counters.
- O3 parallelizes its own rewrite across functions; `--threads 1` fixes the order (`optimize/README.md`, "The plan puts each function in a wave...").
- Profiling: executables have function names but no line/unwind tables; inlined code is charged to the caller (`docs/GUIDE.md:283`). `perf record ./app` works; `tools/frames/README.md` describes attributing inlined frames for O3 builds (needs a recording compiler build; "None of this is proved, so run every command below in a sandbox").
- Type depth limit 128 (`--//bazel:max_type_depth`); deeply generic iterator/closure towers can abort at run time (`REFERENCE.md:445-446`).

---

## 9. Gotchas vs Rust (threads and perf)

1. Plain `JoinHandle::join(self) -> T` and `Mutex::lock(&self) -> MutexGuard` — **no `Result`, no `unwrap`** (`docs/GUIDE.md:250`). In the dialect they return `Result<T, Infallible>` / `LockResult<..>` that are always `Ok`, so `.unwrap()` or `let Ok(x) = h.join()` is required there.
2. `thread::join(first, second) -> (A, B)` is the fork-join primitive and lets closures **borrow**; `spawn` needs `'static`. Rust has no such function.
3. `spawn`'s result type needs `T: Drop` (plain Rattle: `#[derive(Drop)]`; dialect: implicit). Plain `spawn` **aborts** when refused a thread; `Builder::spawn` returns `Err(errno 11)` and **drops the closure** (so it needs `F: Drop`).
4. Plain `Scope<'env>` has one lifetime and "its threads can't borrow the scope itself" (no nested `scope.spawn` from a spawned closure); the dialect's `Scope<'scope, 'env>` behaves like Rust's. Plain `ScopedJoinHandle::join` doesn't wait for thread locals; the dialect's `join` and scope end do.
5. Plain `JoinHandle` lacks `thread()`/`is_finished()`; plain `Builder::name` is ignored; the main thread has no name.
6. Channels (`std::sync::mpsc`) exist **only in the dialect**; they are a mutex-guarded `VecDeque`, so `try_recv` can block briefly and `Receiver` isn't `Sync`.
7. No `AtomicF32`; `fetch_and/or/xor/max/min` are CAS loops; `compare_exchange_weak` never fails spuriously; only `SeqCst` is stronger than `Relaxed`.
8. No `static mut`; statics built from library constructors (`AtomicUsize::new`, `Mutex::new`, `OnceLock::new`) and any `thread_local!` need `const_eval = True` on the crate's rule.
9. `thread_local!` keys are `const` items with a private module of the same name; `with` closures must be `Unconditional` (automatic in the dialect); large initial values should be boxed; main-thread locals are never dropped (so a `BufWriter` in one isn't flushed).
10. `Instant::now`, `elapsed`, `sleep`, `available_parallelism` are `#[unconfined]`/`#[partial]`: free in dialect crates, impossible inside confined/`#[total]` plain functions. `sleep`/`now` abort if Linux refuses the call; use `try_sleep`/`try_now` to get `Err`.
11. Stack: thread stack default is `ulimit -s` (8 MiB when unlimited); overflow dies silently with `SIGTRAP`; specialized/O3 frames can be larger than baseline ones; dialect `Builder::stack_size` floors at 64 KiB.
12. Dialect `spawn` is heavier than plain `spawn` (two `Arc`s + a `Mutex` + waiting for thread-local destructors on `join`); use `thread::join` or `std::lang::rust::native::thread` in hot fork-join code.
13. Generic code is shared by default (dictionary passing, 256 MiB table space); only the specializer copies it, and `dyn` calls stay shared — keep kernels concrete and in their own small functions.
14. Dialect code keeps bounds/overflow checks; plain Rattle unproved code has **none** (and no safety). Casts in the dialect truncate/saturate instead of leaving goals.
15. Raw-pointer types are `!Send`/`!Sync` until you write `unsafe impl`; such types also need `impl Owns` for proofs (irrelevant unproved, but the compiler still requires `unsafe` to share them).
16. `for x in &vec` works only for `Global` vectors — use `.iter()`/`.iter_mut()` (`std/README.md:159`); `Vec::extend` takes elements or references to `Copy` ones; `collect` always allocates a new buffer.
17. `drop(guard)` on a *Leveled* mutex guard is a proof bug (use `guard.unlock()`); irrelevant for plain `Mutex<T>` where `drop(guard)` is fine (`tests/programs/mutex/src/main.rs:12`).

---

## 10. Where to copy from
| Need | File |
|---|---|
| Fork-join over disjoint slice halves (safe, proved) | `examples/chunks/src/lib.rt` |
| Parallel render with many bands, `thread::join` recursion | `examples/ray_tracer/fast/src/threads.rt` |
| Fork only when halves are big enough | `examples/ray_tracer/fast/src/plan.rt:91-104` |
| Dialect scoped threads + atomics, generic `Fn(&mut T) + Sync` | `tests/dialect/threads/src/main.rt`, `tests/dialect/generic_threads/src/main.rt` |
| Statics with atomics/`Mutex`/`Once`/`OnceLock` (needs `const_eval`) | `tests/dialect/shared_statics/src/main.rt` |
| `thread_local!` with `Cell`/`RefCell` | `tests/dialect/locals/src/main.rt`, `tests/dialect/kept_handles/src/main.rs` |
| Plain `Mutex`+`Arc` from a `.rs` file | `tests/programs/mutex/src/main.rs` |
| Big stacks | `library/std/tests/threads/deep_join/src/main.rt`, `tests/ffi/threads/src/main.rt` |
| `Builder` returning `io::Result` | `library/std/tests/threads/builder/src/lib.rt` |
| O3 release binary rule | `examples/ray_tracer/demo/BUILD.bazel` (`o3 = True, whole_program = True, fallback = False`) |
| 8-lane f32 SIMD wrapper with `#[inline(always)]` | `examples/ray_tracer/lanes/src/floats.rt` |
