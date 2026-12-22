#ifndef RPC_LIFECYCLE_FAKE_INTERFACE_H
#define RPC_LIFECYCLE_FAKE_INTERFACE_H
#ifndef RPC_LIFECYCLE_FAKE_RPC
#error "Test-only interface; Android builds must use the actual QAIC generated header"
#endif
#include <remote.h>
#define qcs_decoder_block_URI "fake-rpc-lifecycle"
int qcs_decoder_block_open(const char *, remote_handle64 *);
int qcs_decoder_block_close(remote_handle64);
int qcs_decoder_block_release(remote_handle64, int *);
int qcs_decoder_block_load(remote_handle64, const unsigned char *, int, const unsigned char *, int, int *);
int qcs_decoder_block_run(remote_handle64, int, int, const unsigned char *, int, unsigned char *, int, unsigned char *, int);
int qcs_decoder_block_truncate(remote_handle64, int, int *);
int qcs_decoder_block_read_kv(remote_handle64, int, unsigned char *, int, unsigned char *, int);
int qcs_decoder_block_write_kv(remote_handle64, int, const unsigned char *, int, const unsigned char *, int, int *);
#endif
