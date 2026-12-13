# The test files and the tier of each ("Tests" in CODE.md, TreeAMR's
# TESTING.md for the rules). Every test file runs on its own after the
# helper files, so any split of them over processes is a correct one: the
# weights below only balance it. The split itself is the shared module's
# (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`); the whole suite
# is under a minute, so it runs in one process.

# The helper files every test process includes: the layouts under test,
# random points, the glue's point map and quadrature.
const TEST_HELPERS = ["helpers/layouts.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, and the first tier that runs it.
# A file in the quick tier may still leave testsets to a later tier
# (`@tier`, `@tier_each`). The seconds are the laptop's (no forced bounds
# checks, one process, 2026-12-13).
const TEST_FILES = [testfile("map_tests", 10),
                    testfile("atlas_tests", 15),
                    testfile("forest_tests", 3),
                    testfile("volume_tests", 1),
                    testfile("symmetric_tests", 23),
                    testfile("unified_tests", 14),
                    testfile("device_tests", 2)]
