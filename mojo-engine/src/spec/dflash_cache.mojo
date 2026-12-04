# dflash_cache.mojo - the DFlash draft's own KV storage
# (Wave PL-SPEC).
#
# Mirror of crates/dflash/src/cache.rs in semantics: filled
# ONLY by the model's injection pass with K/V projected from
# the fused target conditioning at target positions; read by
# the drafting pass; never written by the drafting pass, and
# never checkpointed by the target-side machinery (the
# draft's rollback story is the speculator's capture staging,
# spec/dflash_speculator.mojo). Sliding-window eviction is a
# READ-side mask in the attention step, exactly as the Rust
# cache states it, so rows are kept and overwrite-after-
# rewind stays trivially correct.
#
# Layout (an internal difference from the Rust per-layer
# maps, stated plainly): positions are contiguous from 0 and
# every layer is injected at the same positions, so storage
# is position-major flat lists - index (position, layer) at
# (position * layers + layer) * width. Insertion is per
# position BLOCK (all layers at once), where the Rust cache
# inserts per (layer, position); the observable contract
# (len, contains, per-layer row reads in position order) is
# the same.

from diag import log_debug
from telemetry import emit_span_oneshot


struct DflashCache(Copyable, Movable):
    """Per-position K/V rows for every draft layer."""

    var layers: Int
    var k_width: Int
    var v_width: Int
    var keys: List[Float32]
    var values: List[Float32]
    var length: Int

    def __init__(out self, layers: Int, k_width: Int, v_width: Int):
        self.layers = layers
        self.k_width = k_width
        self.v_width = v_width
        self.keys = List[Float32]()
        self.values = List[Float32]()
        self.length = 0

    def len(self) -> Int:
        """Committed positions held (the same for every layer)."""
        return self.length

    def contains(self, position: Int) -> Bool:
        return position >= 0 and position < self.length

    def insert_block(
        mut self, position: Int, k_rows: List[Float32], v_rows: List[Float32]
    ) raises:
        """Store (or overwrite) one position's rows for ALL
        layers: k_rows flat [layers][k_width], v_rows flat
        [layers][v_width]. Appending extends at exactly
        `length`; any other position must already be held
        (overwrite after a target rewind)."""
        if len(k_rows) != self.layers * self.k_width:
            var _diag_msg_1 = (
"spec_dflash_cache_shape: insert k rows have "
                + String(len(k_rows))
                + " floats, expected layers * k_width = "
                + String(self.layers * self.k_width)
            )
            _ = emit_span_oneshot("insert_block")
            _ = log_debug("spec.dflash.cache", _diag_msg_1)
            raise Error(_diag_msg_1)
        if len(v_rows) != self.layers * self.v_width:
            var _diag_msg_2 = (
"spec_dflash_cache_shape: insert v rows have "
                + String(len(v_rows))
                + " floats, expected layers * v_width = "
                + String(self.layers * self.v_width)
            )
            _ = log_debug("spec.dflash.cache", _diag_msg_2)
            raise Error(_diag_msg_2)
        if position == self.length:
            for i in range(len(k_rows)):
                self.keys.append(k_rows[i])
            for i in range(len(v_rows)):
                self.values.append(v_rows[i])
            self.length += 1
        elif position >= 0 and position < self.length:
            var k_base = (position * self.layers) * self.k_width
            var v_base = (position * self.layers) * self.v_width
            for i in range(len(k_rows)):
                self.keys[k_base + i] = k_rows[i]
            for i in range(len(v_rows)):
                self.values[v_base + i] = v_rows[i]
        else:
            var _diag_msg_3 = (
"spec_dflash_cache_gap: insert at position "
                + String(position)
                + " with cache length "
                + String(self.length)
                + "; positions arrive contiguously or overwrite"
                + " a held position"
            )
            _ = log_debug("spec.dflash.cache", _diag_msg_3)
            raise Error(_diag_msg_3)
        _ = log_debug(
            "spec.dflash.cache",
            "insert position "
            + String(position)
            + " len "
            + String(self.length),
        )

    def key_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """One layer's key row at one held position."""
        if layer < 0 or layer >= self.layers or not self.contains(position):
            var _diag_msg_4 = (
"spec_dflash_cache_shape: key read at layer "
                + String(layer)
                + " position "
                + String(position)
                + " outside the cache (layers "
                + String(self.layers)
                + ", len "
                + String(self.length)
                + ")"
            )
            _ = emit_span_oneshot("key_row")
            _ = log_debug("spec.dflash.cache", _diag_msg_4)
            raise Error(_diag_msg_4)
        var base = (position * self.layers + layer) * self.k_width
        var out = List[Float32](capacity=self.k_width)
        for i in range(self.k_width):
            out.append(self.keys[base + i])
        return out^

    def value_row(self, layer: Int, position: Int) raises -> List[Float32]:
        """One layer's value row at one held position."""
        if layer < 0 or layer >= self.layers or not self.contains(position):
            var _diag_msg_5 = (
"spec_dflash_cache_shape: value read at layer "
                + String(layer)
                + " position "
                + String(position)
                + " outside the cache (layers "
                + String(self.layers)
                + ", len "
                + String(self.length)
                + ")"
            )
            _ = emit_span_oneshot("value_row")
            _ = log_debug("spec.dflash.cache", _diag_msg_5)
            raise Error(_diag_msg_5)
        var base = (position * self.layers + layer) * self.v_width
        var out = List[Float32](capacity=self.v_width)
        for i in range(self.v_width):
            out.append(self.values[base + i])
        return out^
