// Expert streaming's record copies of a host-written list (`routed_copy` in
// routed.seismic), over the backend's shim
// (streaming/contract.hpp) and the includer's record-address hooks
// (`STREAMING_COPY_FROM`, `STREAMING_COPY_TO`), byte for byte
// (`streaming_copy_bytes`): each listed (from, to) pair's record of `bytes`
// bytes of the source into the destination. The includer includes
// streaming/list.hpp first.

// A copy of the step's list (`routed_copy`): each group copies its own
// LIST_PART-byte parts of the listed records in turn, from item `first`, a
// group's items `groups` apart (an entry's parts its items), its threads
// striding over each part. A list written for another step copies nothing.
// Every thread of the group calls it.
#define STREAMING_LIST_COPY_INLINE(SOURCE_ARG, LIST_ARG, STEP_ARG, DEST_ARG, BYTES_ARG, FIRST_ARG, GROUPS_ARG,          \
    GROUP_ARG, TID_ARG, THREADS_ARG)                                                                                    \
    do {                                                                                                                \
        const u64 _slcp_stride = SEISMIC_LIST_STRIDE_0;                                                                 \
        const u64 _slcp_bytes = (BYTES_ARG);                                                                            \
        const u32 _slcp_tid = (TID_ARG);                                                                                \
        const u32 _slcp_threads = (THREADS_ARG);                                                                        \
        u32 _slcp_entries;                                                                                              \
        STREAMING_STEP_ENTRIES_INLINE((LIST_ARG), _slcp_stride, (STEP_ARG), _slcp_tid, _slcp_entries);                  \
        const u64 _slcp_part = SEISMIC_CONST_LIST_PART;                                                                 \
        const u32 _slcp_parts = streaming_narrow_quotient(_slcp_bytes + _slcp_part - 1, _slcp_part);                    \
        STREAMING_LIST_ITEMS(_slcp_item, _slcp_entries, _slcp_parts, (FIRST_ARG), (GROUPS_ARG)) {                       \
            STREAMING_LIST_CHUNK_INLINE((LIST_ARG), _slcp_stride, _slcp_item, _slcp_parts, _slcp_entries,               \
                _slcp_tid, _slcp_threads);                                                                              \
            const u32 _slcp_entry = _slcp_item / _slcp_parts;                                                           \
            const int _slcp_from = streaming_list_from(_slcp_entry, (GROUP_ARG));                                       \
            const int _slcp_to = streaming_list_to(_slcp_entry, (GROUP_ARG));                                           \
            const u64 _slcp_at = u64(_slcp_item % _slcp_parts) * _slcp_part;                                            \
            const u64 _slcp_len = _slcp_bytes - _slcp_at < _slcp_part ? _slcp_bytes - _slcp_at : _slcp_part;            \
            streaming_copy_bytes(STREAMING_COPY_FROM((SOURCE_ARG), _slcp_from) + _slcp_at,                              \
                STREAMING_COPY_TO((DEST_ARG), _slcp_to) + _slcp_at, _slcp_len, u64(_slcp_tid), u64(_slcp_threads));     \
        }                                                                                                               \
    } while (false)

STREAMING_FN void streaming_list_copy(STREAMING_RECORDS source, STREAMING_SYSTEM_READ list, int step,
    STREAMING_RECORDS destination, u64 bytes, u32 first, u32 groups, STREAMING_GROUP_PARAM, u32 tid,
    u32 threads STREAMING_WORDS_PARAM) {
    STREAMING_LIST_COPY_INLINE(source, list, step, destination, bytes, first, groups, streaming_group, tid, threads);
}
