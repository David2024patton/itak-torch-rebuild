# dispatch package - Wave H3 tuned dispatch: the kernel
# variant table keyed by (call site, tensor type, shape
# class, arch, batch class), with a loud named-miss alarm.
# Modules (cycle-1 fix L166 split): keys (names and the
# key/entry/decision types), resolution (DispatchTable),
# seeded (the seeded and empty tables), flags
# (EffectiveFlags and the flag-application seam), parser
# (the operator table text format), and table (the
# facade re-exporting the whole surface).
