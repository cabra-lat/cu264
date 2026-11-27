/*
 * cu264 CLI tool: probe | encode | decode | bench
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cu264.h"

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s probe\n"
        "  %s encode -i in.nv12 -o out.h264 -w W -h H [--fps 30] [--bitrate 4500]\n"
        "            [--preset medium] [--profile baseline] [--no-deblock] [--no-halfpel] [--no-p-intra]\n"
        "  %s decode -i in.h264 -o out.yuv [--nv12]\n"
        "  %s bench [-w 1280] [-h 720] [-n 120] [--preset medium] [--profile baseline]\n"
        "\nPresets:  ultrafast, superfast, veryfast, faster, fast, medium (default), slow\n"
        "Profiles: baseline (Constrained Baseline, default)\n",
        prog, prog, prog, prog);
}

static int cmd_probe(void) {
    char name[128] = {0};
    int ok = cu264_probe(name, (int)sizeof(name));
    if (ok) {
        printf("cu264: READY (GPU: %s, 10 CUDA kernels loaded)\n", name[0] ? name : "NVIDIA CUDA");
        return 0;
    }
    fprintf(stderr, "cu264: FAILED (no CUDA Driver / compatible GPU)\n");
    return 1;
}

static int cmd_encode(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL;
    const char *preset_name = "medium", *profile_name = "baseline";
    int w = 0, h = 0, fps = 30, br = 4500, no_deb = 0, no_hp = 0, no_pi = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") && i + 1 < argc) h = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) fps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bitrate") && i + 1 < argc) br = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_name = argv[++i];
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) profile_name = argv[++i];
        else if (!strcmp(argv[i], "--no-deblock")) no_deb = 1;
        else if (!strcmp(argv[i], "--no-halfpel")) no_hp = 1;
        else if (!strcmp(argv[i], "--no-p-intra")) no_pi = 1;
    }
    if (!in_path || !out_path || w <= 0 || h <= 0) { usage(argv[0]); return 1; }

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, fps, br);
    if (cu264_enc_config_preset(&cfg, preset_name) != 0) {
        fprintf(stderr, "Unknown --preset '%s' (supported: ultrafast, superfast, veryfast, faster, fast, medium, slow)\n", preset_name);
        return 1;
    }
    if (cu264_enc_config_profile(&cfg, profile_name) != 0) {
        fprintf(stderr, "Unsupported --profile '%s' (cu264 supports H.264 Constrained Baseline: 'baseline')\n", profile_name);
        return 1;
    }
    if (no_deb) cfg.enable_deblock = 0;
    if (no_hp)  cfg.enable_halfpel = 0;
    if (no_pi)  cfg.enable_p_intra = 0;

    FILE *fi = fopen(in_path, "rb");
    FILE *fo = fopen(out_path, "wb");
    if (!fi || !fo) { perror("fopen"); return 1; }

    void *enc = cu264_enc_create(&cfg);
    if (!enc) { fprintf(stderr, "cu264_enc_create failed\n"); return 1; }

    size_t y_sz = (size_t)w * h;
    size_t uv_sz = y_sz / 2;
    uint8_t *buf = (uint8_t *)malloc(y_sz + uv_sz);
    int fno = 0;
    double sum_gpu = 0.0, sum_pack = 0.0;
    size_t total_bytes = 0;

    while (fread(buf, 1, y_sz + uv_sz, fi) == y_sz + uv_sz) {
        const uint8_t *au = NULL;
        Cu264EncStats st;
        if (cu264_enc_encode_nv12(enc, buf, w, buf + y_sz, w, 0, &au, &st) != 0) {
            fprintf(stderr, "encode error at frame %d\n", fno);
            return 1;
        }
        fwrite(au, 1, (size_t)st.bytes, fo);
        sum_gpu += st.gpu_ms;
        sum_pack += st.pack_ms;
        total_bytes += (size_t)st.bytes;
        fno++;
    }

    printf("Encoded %d frames (%dx%d@%d, preset=%s profile=%s %s/%s/%s): %.1f KB, avg gpu=%.2fms pack=%.2fms (%.1f FPS)\n",
           fno, w, h, fps, preset_name, profile_name,
           cfg.enable_deblock ? "deblock" : "nodeblock",
           cfg.enable_halfpel ? "halfpel" : "fullpel",
           cfg.enable_p_intra ? "p-intra" : "p-only",
           (double)total_bytes / 1024.0,
           fno ? sum_gpu / fno : 0.0,
           fno ? sum_pack / fno : 0.0,
           (fno && (sum_gpu + sum_pack) > 0) ? (1000.0 * fno / (sum_gpu + sum_pack)) : 0.0);

    cu264_enc_destroy(enc);
    free(buf);
    fclose(fi);
    fclose(fo);
    return 0;
}

static int find_sc(const uint8_t *buf, size_t n, size_t start, size_t *sc_len) {
    for (size_t i = start; i + 2 < n; i++) {
        if (buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1) {
            if (sc_len) *sc_len = 3;
            return (int)i;
        }
        if (i + 3 < n && buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 0 && buf[i + 3] == 1) {
            if (sc_len) *sc_len = 4;
            return (int)i;
        }
    }
    return -1;
}

static int cmd_decode(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL;
    int as_nv12 = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--nv12")) as_nv12 = 1;
    }
    if (!in_path || !out_path) { usage(argv[0]); return 1; }

    FILE *fi = fopen(in_path, "rb");
    FILE *fo = fopen(out_path, "wb");
    if (!fi || !fo) { perror("fopen"); return 1; }

    fseek(fi, 0, SEEK_END);
    long fsz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    uint8_t *bs = (uint8_t *)malloc((size_t)fsz);
    if (!bs || fread(bs, 1, (size_t)fsz, fi) != (size_t)fsz) return 1;
    fclose(fi);

    void *dec = cu264_dec_create();
    if (!dec) { fprintf(stderr, "cu264_dec_create failed\n"); return 1; }

    // Group Annex-B NALs into one Access Unit per VCL slice NAL (1 or 5)
    size_t pos = 0;
    int frames = 0;
    double sum_parse = 0.0, sum_gpu = 0.0;
    while (pos < (size_t)fsz) {
        size_t au_start = pos;
        int got_vcl = 0;
        size_t scan = pos;
        size_t au_end = (size_t)fsz;
        while (scan < (size_t)fsz) {
            size_t sc_len = 0;
            int sc = find_sc(bs, (size_t)fsz, scan, &sc_len);
            if (sc < 0) { au_end = (size_t)fsz; break; }
            size_t hdr_pos = (size_t)sc + sc_len;
            if (hdr_pos >= (size_t)fsz) break;
            uint8_t nt = bs[hdr_pos] & 0x1F;
            if (got_vcl) {
                au_end = (size_t)sc;
                break;
            }
            if (nt == 1 || nt == 5) got_vcl = 1;
            scan = hdr_pos + 1;
        }
        if (!got_vcl) break;

        Cu264DecFrame fr;
        int rc = cu264_dec_decode_au(dec, bs + au_start, (int)(au_end - au_start), &fr);
        if (rc < 0) {
            fprintf(stderr, "decode failed at byte %zu (frame %d)\n", au_start, frames);
            return 1;
        }
        if (rc > 0) {
            if (as_nv12) {
                fwrite(fr.nv12, 1, (size_t)fr.width * fr.height * 3u / 2u, fo);
            } else {
                for (int y = 0; y < fr.height; y++) fwrite(fr.y + (size_t)y * fr.y_stride, 1, (size_t)fr.width, fo);
                for (int y = 0; y < fr.height / 2; y++) fwrite(fr.u + (size_t)y * fr.uv_stride, 1, (size_t)fr.width / 2, fo);
                for (int y = 0; y < fr.height / 2; y++) fwrite(fr.v + (size_t)y * fr.uv_stride, 1, (size_t)fr.width / 2, fo);
            }
            frames++;
            sum_parse += fr.parse_ms;
            sum_gpu += fr.gpu_ms;
        }
        pos = au_end;
    }

    printf("Decoded %d frames: avg parse=%.2fms gpu=%.2fms (%.1f FPS)\n",
           frames,
           frames ? sum_parse / frames : 0.0,
           frames ? sum_gpu / frames : 0.0,
           (frames && (sum_parse + sum_gpu) > 0) ? (1000.0 * frames / (sum_parse + sum_gpu)) : 0.0);

    cu264_dec_destroy(dec);
    free(bs);
    fclose(fo);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    int w = 1280, h = 720, n = 120;
    const char *preset_name = "medium", *profile_name = "baseline";
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-w") && i + 1 < argc) w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") && i + 1 < argc) h = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_name = argv[++i];
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) profile_name = argv[++i];
    }
    char gname[128] = {0};
    if (!cu264_probe(gname, sizeof(gname))) { fprintf(stderr, "CUDA GPU unavailable\n"); return 1; }

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, 60, 5000);
    if (cu264_enc_config_preset(&cfg, preset_name) != 0) {
        fprintf(stderr, "Unknown --preset '%s' (supported: ultrafast, superfast, veryfast, faster, fast, medium, slow)\n", preset_name);
        return 1;
    }
    if (cu264_enc_config_profile(&cfg, profile_name) != 0) {
        fprintf(stderr, "Unsupported --profile '%s' (cu264 supports H.264 Constrained Baseline: 'baseline')\n", profile_name);
        return 1;
    }
    void *enc = cu264_enc_create(&cfg);
    void *dec = cu264_dec_create();
    if (!enc || !dec) { fprintf(stderr, "context creation failed\n"); return 1; }

    size_t y_sz = (size_t)w * h, uv_sz = y_sz / 2;
    uint8_t *y_buf = (uint8_t *)malloc(y_sz);
    uint8_t *uv_buf = (uint8_t *)malloc(uv_sz);
    uint8_t *enc_rec_nv12 = NULL;
    (void)enc_rec_nv12;

    double egpu = 0.0, epack = 0.0, dparse = 0.0, dgpu = 0.0;
    size_t total_bytes = 0;

    for (int f = 0; f < n; f++) {
        for (int r = 0; r < h; r++) {
            for (int c = 0; c < w; c++) {
                y_buf[r * w + c] = (uint8_t)(((c + f * 3) ^ (r + f)) & 0xFF);
            }
        }
        // Bright moving rectangle to exercise half-pel & intra fallback at cut frame n/2
        int bx = (f * 5) % (w - 160), by = (f * 3) % (h - 120);
        if (f >= n / 2) {
            for (int r = 0; r < 120; r++) {
                for (int c = 0; c < 160; c++) {
                    y_buf[(by + r) * w + (bx + c)] = (uint8_t)(200 + ((r + c) & 31));
                }
            }
        }
        for (size_t i = 0; i < uv_sz; i += 2) {
            uv_buf[i + 0] = (uint8_t)(100 + ((f + i) & 31));
            uv_buf[i + 1] = (uint8_t)(140 - ((f + i) & 31));
        }

        const uint8_t *au = NULL;
        Cu264EncStats es;
        if (cu264_enc_encode_nv12(enc, y_buf, w, uv_buf, w, 0, &au, &es) != 0) {
            fprintf(stderr, "encode failed %d\n", f); return 1;
        }
        Cu264DecFrame df;
        if (cu264_dec_decode_au(dec, au, es.bytes, &df) != 1 || df.width != w || df.height != h) {
            fprintf(stderr, "decode failed %d\n", f); return 1;
        }
        if (f >= 2) { // skip cold frame 0..1 from avg
            egpu += es.gpu_ms; epack += es.pack_ms;
            dparse += df.parse_ms; dgpu += df.gpu_ms;
        }
        total_bytes += (size_t)es.bytes;
    }

    int wn = (n > 2) ? (n - 2) : n;
    printf("GPU: %s (%dx%d x %d frames, preset=%s, profile=%s)\n", gname, w, h, n, preset_name, profile_name);
    printf("Encode v2: GPU=%.2fms + CAVLC=%.2fms = %.2fms/frame (%.1f FPS) | %.1f kbps\n",
           egpu / wn, epack / wn, (egpu + epack) / wn, 1000.0 * wn / (egpu + epack),
           (total_bytes * 8.0) / ((double)n / 60.0) / 1000.0);
    printf("Decode v1: Parse=%.2fms + GPU=%.2fms = %.2fms/frame (%.1f FPS)\n",
           dparse / wn, dgpu / wn, (dparse + dgpu) / wn, 1000.0 * wn / (dparse + dgpu));

    cu264_dec_destroy(dec);
    cu264_enc_destroy(enc);
    free(y_buf); free(uv_buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    if (argc == 2 && (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"))) {
        usage(argv[0]);
        return 0;
    }
    if (!strcmp(argv[1], "probe")) return cmd_probe();
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
    usage(argv[0]);
    return 1;
}
