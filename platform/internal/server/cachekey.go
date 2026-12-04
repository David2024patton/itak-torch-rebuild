package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

// chatCacheable reports whether a chat request may use the
// response cache at all. An unseeded temperature > 0 request asks
// the sampler for variation; caching it would replay the first
// caller's sample byte-identical to every later identical caller
// for the TTL, freezing the variation the temperature was set to
// obtain. Seeded requests are deterministic (same seed, same
// sample) and temperature 0 is greedy, so both keep the cache.
// Uncacheable requests skip the read AND the write and answer
// X-Torch-Cache: skip.
func chatCacheable(req *chatRequest) bool {
	return req.Seed != nil || req.Temperature == nil || *req.Temperature <= 0
}

func chatCacheKey(req *chatRequest) string {
	// Pointer fields marshal distinctly from absent ones, so temperature
	// 0 and no temperature do not collide. Every field of the request
	// is in the hash; that distinctness is pinned field by field in
	// cachekey_internal_test.go and over HTTP in server_cache_test.go,
	// because a key that silently stops covering a field serves one
	// caller's completion to every other caller of the model.
	b, _ := json.Marshal(req)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
