"""One macro for the example programs: a dev binary for iterating and an O3 twin for measurements."""

load("@rattle//bazel:rules.bzl", "rattle_binary")

def rt_example(name, deps):
    """Declares `name` (a dev build) and `name_o3` (optimized, whole program) from src/main.rs."""
    rattle_binary(
        name = name,
        cc_deps = [],
        foreign_stack = 2 << 20,
        proved = False,
        deps = deps,
    )
    rattle_binary(
        name = name + "_o3",
        cc_deps = [],
        foreign_stack = 2 << 20,
        o3 = True,
        proved = False,
        whole_program = True,
        deps = deps,
    )
