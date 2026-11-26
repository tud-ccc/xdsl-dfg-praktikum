// C ABI for the CPU dataflow (KPN) runtime.

#ifndef KPN_RUNTIME_H
#define KPN_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Return codes for kpn_pull
#define KPN_OK     0
#define KPN_CLOSED 1

typedef struct kpn_chan kpn_chan;

// Bounded channel
kpn_chan* kpn_chan_create(int64_t depth);
// Blocking receive
int32_t kpn_pull(kpn_chan* ch, void** dst);
// Blocking send
void kpn_push(kpn_chan* ch, void* token);
// Close
void kpn_close(kpn_chan* ch);
// Tokens
void* kpn_token_alloc(int64_t size);
void kpn_token_free(void* token);
// Register a process
void kpn_spawn(void (*body)(void*), void* ctx);
// Run the registered processes. Pass 0 for an automatic worker count.
void kpn_run(int32_t num_threads);
// Cumulative token counts on a channel
void kpn_chan_stats(kpn_chan* ch, int64_t* pushed, int64_t* pulled);
// Register a named process so the runtime can record its firings.
void kpn_spawn_named(void (*body)(void*), void* ctx, const char* name);
// Bracket one firing
void kpn_fire_begin(void);
void kpn_fire_end(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KPN_RUNTIME_H */