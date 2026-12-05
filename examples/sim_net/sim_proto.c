#include "sim_net/sim_proto.h"
#include "gold/gold_cpu.h"
#include "sim_net/sim_codec.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *sim_net_kind_name(SimNetKind kind) {
    switch (kind) {
        case SIM_KIND_GRANBOX:      return "granbox";
        case SIM_KIND_CONCRETE:     return "concrete";
        case SIM_KIND_CONCRETE_RVE: return "concrete_rve";
        default:                    return "none";
    }
}

int sim_net_parse_endpoint(const char *spec, char *out_host, size_t host_cap, uint16_t *out_port) {
    if (spec == nullptr || spec[0] == '\0' || out_host == nullptr || host_cap < 16u || out_port == nullptr) {
        return -1;
    }

    const char *colon = strrchr(spec, ':');
    const char *port_s = nullptr;
    if (colon == nullptr) {
        char *end = nullptr;
        errno = 0;
        unsigned long pv = strtoul(spec, &end, 10);
        if (errno == 0 && end != spec && *end == '\0' && pv >= 1ul && pv <= 65535ul) {
            snprintf(out_host, host_cap, "127.0.0.1");
            *out_port = (uint16_t)pv;
            return 0;
        }
        if (strlen(spec) >= host_cap) return -1;
        snprintf(out_host, host_cap, "%s", spec);
        *out_port = k_sim_net_default_port;
        return 0;
    }

    size_t hlen = (size_t)(colon - spec);
    if (hlen == 0u) {
        snprintf(out_host, host_cap, "127.0.0.1");
    } else {
        if (hlen >= host_cap) return -1;
        memcpy(out_host, spec, hlen);
        out_host[hlen] = '\0';
    }

    port_s = colon + 1;
    if (port_s[0] == '\0') return -1;
    char *end = nullptr;
    errno = 0;
    unsigned long pv = strtoul(port_s, &end, 10);
    if (errno != 0 || end == port_s || *end != '\0' || pv < 1ul || pv > 65535ul) {
        return -1;
    }
    *out_port = (uint16_t)pv;
    return 0;
}

int sim_net_validate_hdr(const SimNetHdr *hdr) {
    if (hdr == nullptr) return -EINVAL;
    if (hdr->magic != k_sim_net_magic || hdr->version != k_sim_net_version) {
        return -EPROTO;
    }
    if (hdr->payload_len > k_sim_net_max_payload) {
        return -EMSGSIZE;
    }
    switch ((SimNetMsgType)hdr->msg_type) {
        case SIM_MSG_HELLO:
        case SIM_MSG_SET_CONFIG:
            return (hdr->payload_len == sizeof(SimNetConfig)) ? 0 : -EMSGSIZE;
        case SIM_MSG_SET_SLICE:
            return (hdr->payload_len == sizeof(SimNetSlice)) ? 0 : -EMSGSIZE;
        case SIM_MSG_CONTROL:
            return (hdr->payload_len == sizeof(SimNetControl)) ? 0 : -EMSGSIZE;
        case SIM_MSG_PING:
        case SIM_MSG_PONG:
            return (hdr->payload_len == sizeof(SimNetPing)) ? 0 : -EMSGSIZE;
        case SIM_MSG_ACK:
            return (hdr->payload_len == sizeof(SimNetAck)) ? 0 : -EMSGSIZE;
        case SIM_MSG_ADMIN_REQ:
            return (hdr->payload_len == sizeof(SimNetAdminReq)) ? 0 : -EMSGSIZE;
        case SIM_MSG_ADMIN_RESP:
            return (hdr->payload_len >= sizeof(SimNetAdminResp) && hdr->payload_len <= 65536u)
                   ? 0 : -EMSGSIZE;
        case SIM_MSG_ERROR:
            return (hdr->payload_len <= 4096u) ? 0 : -EMSGSIZE;
        case SIM_MSG_INIT_SCENE:
            return (hdr->payload_len >= sizeof(SimNetSceneHdr)) ? 0 : -EMSGSIZE;
        case SIM_MSG_FRAME_STATE:
            return (hdr->payload_len >= sizeof(SimNetFrameHdr)) ? 0 : -EMSGSIZE;
        default:
            return -EPROTO;
    }
}

uint64_t sim_net_packet_checksum(const SimNetHdr *hdr, const void *payload, uint32_t payload_len) {
    if (hdr == nullptr) return 0ull;
    // Cover immutable header metadata + payload using dual-seed hardware Castagnoli CRC32C
    const uint32_t meta[4] = {
        ((uint32_t)hdr->version << 16u) | (uint32_t)hdr->msg_type,
        hdr->seq,
        payload_len,
        hdr->flags,
    };
    uint32_t c_lo = gold_crc32c(0x9E3779B9u, meta, sizeof(meta));
    uint32_t c_hi = gold_crc32c(0x85EBCA6Bu, meta, sizeof(meta));
    if (payload_len > 0u && payload != nullptr) {
        c_lo = gold_crc32c(c_lo, payload, payload_len);
        // Domain-separated second lane folds payload length and first/last word for 64-bit collision resistance
        c_hi = gold_crc32c(c_hi ^ c_lo, payload, payload_len);
    }
    return ((uint64_t)c_hi << 32u) | (uint64_t)c_lo;
}

int sim_net_send_msg(UringNet *u, int fd, SimNetMsgType type, uint32_t seq,
                     uint32_t flags, const void *payload, uint32_t payload_len,
                     uint32_t timeout_ms) {
    if (payload_len > k_sim_net_max_payload) return -EMSGSIZE;
    if (payload_len > 0u && payload == nullptr) return -EINVAL;

    SimNetHdr hdr = {
        .magic       = k_sim_net_magic,
        .version     = k_sim_net_version,
        .msg_type    = (uint16_t)type,
        .seq         = seq,
        .payload_len = payload_len,
        .checksum    = 0ull,
        .flags       = flags,
        .reserved    = 0u,
    };
    hdr.checksum = sim_net_packet_checksum(&hdr, payload, payload_len);

    // Single-syscall scatter-gather send via IORING_OP_SENDMSG (header + payload in 1 TCP write!)
    struct iovec iov[2] = {
        { .iov_base = &hdr, .iov_len = sizeof(hdr) },
        { .iov_base = (void *)(uintptr_t)payload, .iov_len = payload_len },
    };
    return uring_net_sendv_all(u, fd, iov, (payload_len > 0u) ? 2u : 1u, timeout_ms);
}

int sim_net_recv_msg(UringNet *u, int fd, SimNetHdr *out_hdr,
                     uint8_t **io_buf, size_t *io_cap, uint32_t timeout_ms) {
    if (out_hdr == nullptr || io_buf == nullptr || io_cap == nullptr) return -EINVAL;

    SimNetHdr hdr = {0};
    int rc = uring_net_recv_all(u, fd, &hdr, sizeof(hdr), timeout_ms);
    if (rc != 0) return rc;

    rc = sim_net_validate_hdr(&hdr);
    if (rc != 0) return rc;

    if (hdr.payload_len > 0u) {
        if (*io_cap < hdr.payload_len) {
            size_t new_cap = (hdr.payload_len + 4095u) & ~((size_t)4095u);
            uint8_t *nb = realloc(*io_buf, new_cap);
            if (nb == nullptr) return -ENOMEM;
            *io_buf = nb;
            *io_cap = new_cap;
        }
        rc = uring_net_recv_all(u, fd, *io_buf, hdr.payload_len, timeout_ms);
        if (rc != 0) return rc;
    }

    uint64_t calc = sim_net_packet_checksum(&hdr, (hdr.payload_len > 0u) ? *io_buf : nullptr,
                                            hdr.payload_len);
    if (calc != hdr.checksum) {
        return -EBADMSG;
    }

    *out_hdr = hdr;
    return 0;
}
