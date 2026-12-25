#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Serialize destruction with every operation. Errors are thread local.
// Version staging can run concurrently with scheduling. Copy error text before the next call.
// A piece may be a partial UTF-8 character. Its storage lasts until engine destruction.
typedef struct slie_engine slie_engine;
// Immutable validated model layout. Strings and dimensions are borrowed until engine destruction.
typedef struct {
    const char *architecture, *output_tensor;
    uint64_t elements, tensor_bytes, tensor_count;
    uint32_t layers, context, hidden, intermediate, heads, kv_heads, vocab, tied_output;
    uint32_t public_prefix_tokens, cpu_q8, cpu_fp32_kv;
} slie_model_layout;
typedef struct {
    const char *name, *type;
    const uint64_t* shape;
    uint64_t rank, offset, bytes;
} slie_tensor_layout;
// Nonzero for layouts limited to frozen plain text inference.
int slie_frozen_only(const slie_engine*);
int slie_get_model_layout(const slie_engine*, slie_model_layout*);
int slie_get_tensor_layout(const slie_engine*, uint64_t index, slie_tensor_layout*);
typedef struct {
    uint64_t id;
    const char* piece;
    size_t bytes;
    uint32_t token, prompt_tokens, generated, finish; // 0 ongoing, 1 stop, 2 length
} slie_event;
typedef struct {
    uint64_t active, queued, reserved, capacity, resident, hits, bytes_per_token,
             batches, processed, peak_batch, peak_active;
} slie_stats;

// CPU and Metal concurrency are resident-request ceilings in [1, INT_MAX].
// For slie_open, slie_open_kv and slie_open_cpu_snapshot, q8=-1 selects Q8 on Qwen2 and FP32 on Llama.
// Admission requires available KV pages. CUDA and HIP currently accept 1..64.
slie_engine* slie_open(const char* path, uint64_t slots, uint64_t bytes, uint32_t concurrency,
                       uint32_t queue_limit, int q8, const char* public_prefix, size_t length);
// As slie_open, with explicit CPU KV storage ("fp32", "bf16", "int8", "int4" or "fp8_e4m3fn").
slie_engine* slie_open_kv(const char* path, uint64_t slots, uint64_t bytes, uint32_t concurrency,
                          uint32_t queue_limit, int q8, const char* public_prefix, size_t length,
                          const char* kv_format);
// FP32 paged Metal. The payload is allocated at open. No CPU fallback. Output adapters share the public prefix.
slie_engine* slie_open_metal(const char* path, uint64_t slots, uint64_t bytes, uint32_t concurrency,
                            uint32_t queue_limit, const char* public_prefix, size_t length);
// Explicit Metal cache storage. Accepts fp32, bf16, int8, int4 or fp8_e4m3fn.
slie_engine* slie_open_metal_kv(const char* path, uint64_t slots, uint64_t bytes, uint32_t concurrency,
                               uint32_t queue_limit, const char* public_prefix, size_t length,
                               const char* kv_format);
// CUDA or HIP shared paged FP32 KV. Backend must match the selected build.
slie_engine* slie_open_discrete(const char* path, uint64_t slots, uint64_t bytes,
                                uint32_t concurrency, uint32_t queue_limit,
                                const char* public_prefix, size_t length, const char* backend);
// CUDA tensor builds also accept fp16 and bf16 KV for eligible models.
slie_engine* slie_open_discrete_kv(const char* path, uint64_t slots, uint64_t bytes,
                                   uint32_t concurrency, uint32_t queue_limit,
                                   const char* public_prefix, size_t length, const char* backend,
                                   const char* kv_format);
// Warm an operator-provided prefix encoded with special tokens enabled.
// Backend is cpu, metal or the configured discrete backend.
slie_engine* slie_open_special(const char* path, uint64_t slots, uint64_t bytes, uint32_t concurrency,
                               uint32_t queue_limit, int q8, const char* public_prefix, size_t length,
                               const char* kv_format, const char* backend);
// Trusted local public KV snapshots. On success restored is 0 for
// local computation and 1 for verified reuse. Existing files are never overwritten.
slie_engine* slie_open_cpu_snapshot(const char* path, uint64_t slots, uint64_t bytes,
                                      uint32_t concurrency, uint32_t queue_limit, int q8,
                                      const char* public_prefix, size_t length, const char* kv_format,
                                      int special, const char* snapshot, int* restored);
slie_engine* slie_open_metal_snapshot(const char* path, uint64_t slots, uint64_t bytes,
                                      uint32_t concurrency, uint32_t queue_limit,
                                      const char* public_prefix, size_t length, const char* kv_format,
                                      int special, const char* snapshot, int* restored);
// Match a non-special prompt against the loaded tokenizer without submitting it.
// Returns 1 on exact match, 0 on mismatch and -1 on error.
int slie_prompt_matches(slie_engine*, const char* text, size_t length,
                        const uint32_t* ids, size_t count);
// Decode one side of a repair for local screening, including embedded special
// tokens. Up to 32768 tokens and 65536 bytes. Returns byte count or -1.
int slie_repair_bytes(slie_engine*, const uint32_t* ids, size_t count, char* out, size_t capacity);
// Decode up to 256 canonical answer tokens into caller storage for intake screening.
// Returns byte count or -1. A final stop token contributes no bytes.
int slie_answer_bytes(slie_engine*, const uint32_t* ids, size_t count, char* out, size_t capacity);
// Before first submission, pin operator-supplied text with 1..63 tokens
// following any shared whole public pages. Include those pages in the text.
// Returns full token count or -1 on error. Each example adds one pinned page.
int slie_add_metal_prefix(slie_engine*, const char* text, size_t length);
// Set while idle. 0 restores default. CPU 1..64, Metal 64..4096 private prompt
// positions per tick. Active decode tokens are separate. Returns 0 or -1 on error.
int slie_set_prefill_budget(slie_engine*, uint32_t positions);
// Additional cap while any active sequence is decoding. Same limits and idle
// requirement as above. Metal also accepts 32. 0 disables this cap without changing the normal budget.
int slie_set_decode_prefill_budget(slie_engine*, uint32_t positions);
// Idle CPU engines only. Above 64 active requests, protect up to this many
// available decoders and at least one pending prompt per tick. 1..63, 0 disables.
int slie_set_decode_reserve(slie_engine*, uint32_t positions);
// Idle CPU engines only. Allow an early return for short prompts sharing
// a prompt-only tick with longer inputs. Boolean 0 (default) or 1.
int slie_set_prefer_short_prompts(slie_engine*, int enabled);
// Idle CPU engines only. Soft target for combined prompt and decode positions
// when both are active. Keep one prompt position even at saturation. 2..64 or 0 (off).
int slie_set_mixed_target(slie_engine*, uint32_t positions);
// Idle Metal engines only. Process 1..4 or 8 pages per lone prompt.
// Only lone intermediate work can exceed four pages. join_pages packing remains capped at four.
int slie_set_metal_prefill_pages(slie_engine*, uint32_t pages);
// Idle Metal only. Tile batches of short prompts. May change logits and sampled tokens.
int slie_set_metal_tiled_prompts(slie_engine*, int enabled);
// Experimental. Combine intermediate pages with tiled greedy prompts (idle Metal workers only).
int slie_set_metal_join_pages(slie_engine*, int enabled);
// Experimental. Let later active prompts use spare budget when a chunk
// cannot fit. Does not change KV admission order. Idle Metal engines only.
int slie_set_metal_backfill(slie_engine*, int enabled);
// Idle Metal only. During decode target one page of prefill, allowing
// one extra chunk for a prompt of at least four private pages.
int slie_set_metal_adaptive_prefill(slie_engine*, int enabled);
// Idle only. Bound queued and unfinished private prompt tokens together.
// Zero disables this limit. Shared cached positions and decode tokens are excluded.
int slie_set_pending_limit(slie_engine*, uint64_t limit);
// Experimental, idle only. Reserve the last outstanding queue slot for
// prompts with at least this many uncached tokens. Zero disables.
int slie_set_last_slot_min(slie_engine*, uint32_t minimum);
// Idle only. Maximum later admissions past each waiting request. Zero retains FIFO.
int slie_set_max_bypasses(slie_engine*, uint32_t limit);
// Idle only. Microseconds of queue priority per additional private prompt
// page when active slots are scarce. Requires positive max bypasses. Zero disables.
int slie_set_prompt_lead_us(slie_engine*, uint32_t lead);
// Create an independent base-version worker in the same trust scope. Shares
// the immutable GGUF, tokenizer and weight upload. Copies scheduler settings
// and shares pinned public pages on CPU. No requests, adapters or private KV transfer.
// Keep source alive during this call. Either worker can close first afterwards.
slie_engine* slie_replica(const slie_engine* source);
int slie_shares_model(const slie_engine* a, const slie_engine* b);
// Physically shared immutable public CPU slots. Zero for separate pools or GPUs.
uint32_t slie_shared_public_tokens(const slie_engine* a, const slie_engine* b);
void slie_close(slie_engine*);
const char* slie_error(void);
uint64_t slie_submit(slie_engine*, const char* prompt, size_t length, uint32_t count,
                     double temperature, uint64_t seed, int special);
// Trusted host only. Two slots by default. An idle engine without staged
// adapters accepts 2 or 3. Draining versions still consume slots. Replicas
// inherit the bound, never the adapters. Returns 0 on success and -1 on error.
int slie_set_adapter_slots(slie_engine*, uint32_t slots);
// Base version 0 does not consume an adapter slot.
// CPU versions share the public KV arena. Metal uploads only the adapter factors.
// Expected IDs are lowercase digest hex. A base parent is 64 zeros.
uint64_t slie_stage(slie_engine*, const char* path, const char* expected_id, const char* expected_parent);
// CPU and Metal. Uses the same slots and retirement rules as output adapters.
uint64_t slie_stage_final_down(slie_engine*, const char* path, const char* expected_id, const char* expected_parent);
// Metal only. Copies one finite threshold per component. Each staged
// version pins its own gate, even when sharing an adapter checkpoint.
// A non-null paired_maximum enables paired intervals across rank halves.
uint64_t slie_stage_gated_down(slie_engine*, const char* path, const char* expected_id,
                               const char* expected_parent, const float* minimum, const float* paired_maximum, uint32_t rank);
int slie_retire(slie_engine*, uint64_t version);
uint64_t slie_submit_version(slie_engine*, uint64_t version, const char* prompt, size_t length,
                             uint32_t count, double temperature, uint64_t seed, int special);
// Returns emitted event count or -1 on failure. Provide min(concurrency, 64) or more events.
int slie_tick(slie_engine*, slie_event* output, size_t capacity);
// Optional parallel array of capacity entries. Each emitted event reports
// the cached token count for this attempt, including private retry reuse.
int slie_tick_cached(slie_engine*, slie_event* output, size_t capacity, uint32_t* cached);
// Optional parallel timing array. Waiting begins after tokenization and ends
// when concurrency and KV capacity permit admission. Active time runs from
// admission through sampling the emitted token. Both are monotonic durations.
typedef struct { uint64_t queue_ns, active_ns; } slie_timing;
int slie_tick_timed(slie_engine*, slie_event* output, size_t capacity,
                    uint32_t* cached, slie_timing* timing);
// Local diagnostics. Sample normally and return raw logits in event order.
// Provide 1..32 distinct vocabulary IDs and a separate output array with
// capacity * count floats. Only emitted rows are filled. No state is retained
// between successful ticks. Retry partial Metal dispatch failures unobserved.
int slie_tick_scores(slie_engine*, slie_event* output, size_t capacity,
                     uint32_t* cached, slie_timing* timing,
                     const uint32_t* ids, size_t count, float* scores, size_t floats);
// Normalized over the entire vocabulary. CPU and discrete engines only.
int slie_tick_logprobs(slie_engine*, slie_event* output, size_t capacity,
                     uint32_t* cached, slie_timing* timing,
                     const uint32_t* ids, size_t count, float* scores, size_t floats);
// Private, single-use CPU or Metal retry of an unfinished greedy request.
// Source may be base or a staged final-only adapter. The target must differ.
// Keep the id, prompt and limit. Generation restarts at 1 with a staged
// output/final-down adapter. Returns 0 without changes if unavailable.
int slie_retry_prompt(slie_engine*, uint64_t id, uint64_t version);
// Metal only. Recompute the private portion of the last prompt page
// (1..64 positions) while retaining earlier pages. Same single-use limit.
int slie_retry_metal_page(slie_engine*, uint64_t id, uint64_t version);
// Legacy Metal-only entry point, base source only.
int slie_retry_metal(slie_engine*, uint64_t id, uint64_t version);
int slie_cancel(slie_engine*, uint64_t id);
slie_stats slie_get_stats(const slie_engine*);
// Active requests still processing their prompt, excluding queued jobs and decoders.
// Processed positions are cumulative and exclude the shared prefix. Supply at
// least max(active, min(concurrency, 64)) entries. Supplying concurrency entries
// always suffices. Serialize a smaller allocation with admission and tick.
// Returns the number written or -1 on error.
typedef struct { uint64_t id, processed; } slie_prompt_progress;
int slie_get_prompt_progress(const slie_engine*, slie_prompt_progress*, size_t capacity);
// Six pool-lifetime counters in order: commands, GPU ns, missing GPU intervals,
// pre-commit to GPU start ns, GPU end to host return ns, invalid splits.
// Use split deltas only when invalid did not increase.
int slie_metal_command_times(slie_engine*, int enabled, uint64_t counters[6]);
// Same six counters plus overlapping host waits and out-of-window clocks.
// Missing, overlapping and out-of-window counts partition invalid splits.
int slie_metal_command_detail(slie_engine*, int enabled, uint64_t counters[8]);
// Same eight counters plus completed dispatch counts for tensor linear,
// tensor SwiGLU, tensor flash, packed flash, regular flash and causal attention.
int slie_metal_dispatch_profile(slie_engine*, int enabled, uint64_t counters[14]);
// The same 14 counters plus the 128-position subset of tensor SwiGLU.
int slie_metal_dispatch_profile_v2(slie_engine*, int enabled, uint64_t counters[15]);
// Toggle Metal timing and read cumulative completed inference commands,
// summed GPU duration in ns, and commands without usable device timestamps.
// Each engine starts disabled. Durations can overlap. Returns -1 on error.
int slie_metal_profile(slie_engine*, int enabled, uint64_t* commands,
                       uint64_t* gpu_ns, uint64_t* missing);
// Same snapshot plus queued and active prompt positions still to compute.
// Excludes public prefix hits and future decode work. Optional output.
slie_stats slie_get_stats_prefill(const slie_engine*, uint64_t* pending);
// Successful native cancellations over this worker's lifetime. Categorize
// by state when removed. Count processed private prompt positions and emitted
// tokens for those requests only. No prefix hits or queued work in token totals.
typedef struct {
    uint64_t cancelled_queued, cancelled_prefill, cancelled_decode,
             cancelled_prompt_tokens, cancelled_generated_tokens;
} slie_cancellations;
// Same locked snapshot plus optional cancellation and unfinished input counters.
slie_stats slie_get_stats_detailed(const slie_engine*, uint64_t* pending,
                                   slie_cancellations* cancellations);
#ifdef __cplusplus
}
#endif
