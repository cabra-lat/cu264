/*
 * cu264 CLI tool: probe | encode | decode | bench
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
static void set_binary_mode(FILE *f) { _setmode(_fileno(f), _O_BINARY); }
#else
static void set_binary_mode(FILE *f) { (void)f; }
#endif

#include "cu264.h"

enum {
    PIX_AUTO = 0,
    PIX_NV12 = 1,
    PIX_YUV420P = 2,
    PIX_Y4M = 3
};

static void print_version(void) {
    printf(
        "cu264 %s\n"
        "Copyright (C) 2026 cabra-lat\n"
        "License GPLv2+: GNU GPL version 2 or later <https://www.gnu.org/licenses/old-licenses/gpl-2.0.html>.\n"
        "This is free software; you are free to change and redistribute it.\n"
        "There is NO WARRANTY, to the extent permitted by law.\n"
        "Source: https://github.com/cabra-lat/cu264\n",
        CU264_VERSION);
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s probe [--device N]\n"
        "  %s encode -i <in|-> -o <out.h264|-> [-w W -h H] [--fps 30] [--bitrate 4500]\n"
        "            [--pix-fmt auto|nv12|yuv420p|i420|y4m] [--preset medium] [--profile baseline]\n"
        "            [--device N] [--no-deblock] [--no-halfpel] [--no-p-intra]\n"
        "  %s decode -i <in.h264|-> -o <out|-> [--nv12 | --y4m] [--fps 30] [--device N]\n"
        "  %s bench [-w 1280] [-h 720] [-n 120] [--fps 60] [--bitrate 5000]\n"
        "           [--preset medium] [--profile baseline] [--device N] [--zero-copy] [--pacing]\n"
        "  %s --version | --help\n"
        "\nPresets:  ultrafast, superfast, veryfast, faster, fast, medium (default), slow\n"
        "Profiles: baseline (Constrained Baseline, default), main (Main + CABAC), high (Constrained High 8x8 + CABAC)\n"
        "Input:    Raw NV12, YUV420p/I420, or YUV4MPEG2 (.y4m, auto-detected on files & stdin)\n"
        "License GPLv2+: GNU GPL version 2 or later; NO WARRANTY <https://github.com/cabra-lat/cu264>.\n",
        prog, prog, prog, prog, prog);
}

/* Read exact n bytes (looping across pipe chunks). Returns 1=ok, 0=clean EOF before any byte, -1=truncated/error. */
static int read_exact(FILE *f, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        size_t r = fread(dst + got, 1, n - got, f);
        if (r == 0) {
            if (ferror(f)) return -1;
            return (got == 0) ? 0 : -1;
        }
        got += r;
    }
    return 1;
}

static int parse_y4m_line_rest(FILE *f, char *line, size_t cap) {
    size_t n = 0;
    for (;;) {
        int c = fgetc(f);
        if (c == EOF) return -1;
        if (c == '\n') break;
        if (n + 1 < cap) line[n++] = (char)c;
    }
    line[n] = '\0';
    return 0;
}

static int parse_y4m_header_fields(char *line, int *w, int *h, int *fps) {
    char *p = line;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r') p++;
        if (!*p) break;
        char *tok = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\r') p++;
        if (*p) *p++ = '\0';
        if (tok[0] == 'W') *w = atoi(tok + 1);
        else if (tok[0] == 'H') *h = atoi(tok + 1);
        else if (tok[0] == 'F') {
            int num = 0, den = 1;
            if (sscanf(tok + 1, "%d:%d", &num, &den) == 2 && num > 0 && den > 0) {
                int f = (num + den / 2) / den;
                if (f < 1) f = 1;
                *fps = f;
            }
        } else if (tok[0] == 'C') {
            const char *csp = tok + 1;
            if (strcmp(csp, "420") && strcmp(csp, "420jpeg") &&
                strcmp(csp, "420mpeg2") && strcmp(csp, "420paldv")) {
                fprintf(stderr, "Unsupported Y4M colorspace '%s' (only 8-bit 4:2:0 supported)\n", tok);
                return -1;
            }
        } else if (tok[0] == 'I') {
            if (tok[1] != 'p' && tok[1] != '?') {
                fprintf(stderr, "Warning: Y4M interlace mode '%s' treated as progressive\n", tok);
            }
        }
    }
    if (*w <= 0 || *h <= 0) {
        fprintf(stderr, "Invalid Y4M header (missing W/H)\n");
        return -1;
    }
    return 0;
}

/* Returns 1 if FRAME read cleanly, 0 on clean EOF, -1 on error. */
static int read_y4m_frame_hdr(FILE *f) {
    uint8_t tag[5];
    int rc = read_exact(f, tag, sizeof(tag));
    if (rc <= 0) return rc;
    if (memcmp(tag, "FRAME", 5) != 0) {
        fprintf(stderr, "Malformed Y4M frame marker\n");
        return -1;
    }
    for (;;) {
        int c = fgetc(f);
        if (c == EOF) return -1;
        if (c == '\n') break;
    }
    return 1;
}

static int parse_pix_fmt(const char *s) {
    if (!strcmp(s, "auto")) return PIX_AUTO;
    if (!strcmp(s, "nv12")) return PIX_NV12;
    if (!strcmp(s, "yuv420p") || !strcmp(s, "i420")) return PIX_YUV420P;
    if (!strcmp(s, "y4m")) return PIX_Y4M;
    return -1;
}

static int has_y4m_ext(const char *p) {
    if (!p) return 0;
    size_t n = strlen(p);
    return (n >= 4 && (!strcmp(p + n - 4, ".y4m") || !strcmp(p + n - 4, ".Y4M")));
}

static int cmd_probe(int argc, char **argv) {
    int dev_id = -1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_id = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown probe option '%s'\n", argv[i]); return 1; }
    }
    char name[128] = {0};
    int cnt = cu264_device_count();
    int ok = cu264_probe_device(dev_id, name, (int)sizeof(name));
    if (ok) {
        printf("cu264: READY (GPU: %s, 16 CUDA kernels loaded, visible GPUs: %d)\n",
               name[0] ? name : "NVIDIA CUDA", cnt);
        return 0;
    }
    fprintf(stderr, "cu264: FAILED (no CUDA Driver / compatible GPU for device %d, visible GPUs: %d)\n", dev_id, cnt);
    return 1;
}

static int cmd_encode(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL;
    const char *preset_name = "medium", *profile_name = "baseline";
    int pix_fmt = PIX_AUTO, dev_id = -1;
    int w = 0, h = 0, fps = 30, fps_set = 0, br = 4500, no_deb = 0, no_hp = 0, no_pi = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") && i + 1 < argc) h = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) { fps = atoi(argv[++i]); fps_set = 1; }
        else if (!strcmp(argv[i], "--bitrate") && i + 1 < argc) br = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_name = argv[++i];
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) profile_name = argv[++i];
        else if (!strcmp(argv[i], "--pix-fmt") && i + 1 < argc) {
            pix_fmt = parse_pix_fmt(argv[++i]);
            if (pix_fmt < 0) {
                fprintf(stderr, "Unsupported --pix-fmt '%s' (supported: auto, nv12, yuv420p, i420, y4m)\n", argv[i]);
                return 1;
            }
        } else if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-deblock")) no_deb = 1;
        else if (!strcmp(argv[i], "--no-halfpel")) no_hp = 1;
        else if (!strcmp(argv[i], "--no-p-intra")) no_pi = 1;
        else { fprintf(stderr, "Unknown encode option '%s'\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!in_path || !out_path) { usage(argv[0]); return 1; }

    int stdin_in = (!strcmp(in_path, "-"));
    int stdout_out = (!strcmp(out_path, "-"));
    FILE *fi = stdin_in ? stdin : fopen(in_path, "rb");
    if (!fi) { perror("fopen input"); return 1; }
    if (stdin_in) set_binary_mode(fi);

    uint8_t pre_buf[10];
    size_t pre_len = 0;
    if (pix_fmt == PIX_AUTO || pix_fmt == PIX_Y4M) {
        int prc = read_exact(fi, pre_buf, sizeof(pre_buf));
        if (prc <= 0) {
            fprintf(stderr, "Failed reading input header\n");
            if (!stdin_in) fclose(fi);
            return 1;
        }
        pre_len = sizeof(pre_buf);
        if (memcmp(pre_buf, "YUV4MPEG2 ", 10) == 0) {
            pix_fmt = PIX_Y4M;
        } else if (pix_fmt == PIX_Y4M) {
            fprintf(stderr, "Expected YUV4MPEG2 header on input\n");
            if (!stdin_in) fclose(fi);
            return 1;
        } else {
            pix_fmt = PIX_NV12;
        }
    }

    if (pix_fmt == PIX_Y4M) {
        char y4m_line[512];
        if (parse_y4m_line_rest(fi, y4m_line, sizeof(y4m_line)) != 0) {
            fprintf(stderr, "Truncated Y4M header\n");
            if (!stdin_in) fclose(fi);
            return 1;
        }
        int y4m_w = 0, y4m_h = 0, y4m_fps = 30;
        if (parse_y4m_header_fields(y4m_line, &y4m_w, &y4m_h, &y4m_fps) != 0) {
            if (!stdin_in) fclose(fi);
            return 1;
        }
        if (w <= 0) w = y4m_w;
        if (h <= 0) h = y4m_h;
        if (!fps_set) fps = y4m_fps;
        pre_len = 0;
    } else if (has_y4m_ext(in_path)) {
        fprintf(stderr, "Warning: .y4m extension detected without YUV4MPEG2 header\n");
    }

    if (w <= 0 || h <= 0) {
        fprintf(stderr, "Missing -w/-h dimensions for raw %s input\n", pix_fmt == PIX_YUV420P ? "yuv420p" : "nv12");
        if (!stdin_in) fclose(fi);
        return 1;
    }

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, fps, br);
    cfg.device_id = dev_id;
    if (cu264_enc_config_preset(&cfg, preset_name) != 0) {
        fprintf(stderr, "Unknown --preset '%s' (supported: ultrafast, superfast, veryfast, faster, fast, medium, slow)\n", preset_name);
        if (!stdin_in) fclose(fi);
        return 1;
    }
    if (cu264_enc_config_profile(&cfg, profile_name) != 0) {
        fprintf(stderr, "Unsupported --profile '%s' (supported: baseline, main, high)\n", profile_name);
        if (!stdin_in) fclose(fi);
        return 1;
    }
    if (no_deb) cfg.enable_deblock = 0;
    if (no_hp)  cfg.enable_halfpel = 0;
    if (no_pi)  cfg.enable_p_intra = 0;

    FILE *fo = stdout_out ? stdout : fopen(out_path, "wb");
    if (!fo) { perror("fopen output"); if (!stdin_in) fclose(fi); return 1; }
    if (stdout_out) set_binary_mode(fo);

    void *enc = cu264_enc_create(&cfg);
    if (!enc) {
        fprintf(stderr, "cu264_enc_create failed\n");
        if (!stdin_in) fclose(fi);
        if (!stdout_out) fclose(fo);
        return 1;
    }

    int cw = (w + 1) >> 1;
    int ch = (h + 1) >> 1;
    size_t y_sz = (size_t)w * h;
    size_t c_sz = (size_t)cw * ch;
    size_t frame_sz = (pix_fmt == PIX_NV12) ? (y_sz + (size_t)w * ch) : (y_sz + 2u * c_sz);
    uint8_t *buf = (uint8_t *)malloc(frame_sz);
    if (!buf) {
        fprintf(stderr, "malloc frame buffer failed\n");
        cu264_enc_destroy(enc);
        if (!stdin_in) fclose(fi);
        if (!stdout_out) fclose(fo);
        return 1;
    }

    int fno = 0;
    double sum_gpu = 0.0, sum_pack = 0.0;
    size_t total_bytes = 0;
    int rc_status = 0;

    for (;;) {
        if (pix_fmt == PIX_Y4M) {
            int fhc = read_y4m_frame_hdr(fi);
            if (fhc == 0) break;
            if (fhc < 0) { rc_status = 1; break; }
        }

        int rrc;
        if (pre_len > 0) {
            size_t copy_n = pre_len < frame_sz ? pre_len : frame_sz;
            memcpy(buf, pre_buf, copy_n);
            pre_len = 0;
            rrc = (copy_n < frame_sz) ? read_exact(fi, buf + copy_n, frame_sz - copy_n) : 1;
            if (rrc == 0) rrc = -1;
        } else {
            rrc = read_exact(fi, buf, frame_sz);
        }
        if (rrc == 0) break;
        if (rrc < 0) {
            fprintf(stderr, "Truncated input frame %d\n", fno);
            rc_status = 1;
            break;
        }

        const uint8_t *au = NULL;
        Cu264EncStats st;
        int erc = (pix_fmt == PIX_NV12)
            ? cu264_enc_encode_nv12(enc, buf, w, buf + y_sz, w, 0, &au, &st)
            : cu264_enc_encode_yuv420p(enc, buf, w, buf + y_sz, cw, buf + y_sz + c_sz, cw, 0, &au, &st);
        if (erc != 0) {
            fprintf(stderr, "encode error at frame %d\n", fno);
            rc_status = 1;
            break;
        }
        if (fwrite(au, 1, (size_t)st.bytes, fo) != (size_t)st.bytes) {
            perror("fwrite");
            rc_status = 1;
            break;
        }
        sum_gpu += st.gpu_ms;
        sum_pack += st.pack_ms;
        total_bytes += (size_t)st.bytes;
        fno++;
    }

    FILE *msg_out = stdout_out ? stderr : stdout;
    const char *fmt_str = (pix_fmt == PIX_Y4M) ? "y4m" : ((pix_fmt == PIX_YUV420P) ? "yuv420p" : "nv12");
    if (rc_status == 0) {
        fprintf(msg_out,
               "Encoded %d frames (%dx%d@%d, %s, preset=%s profile=%s %s/%s/%s): %.1f KB, avg gpu=%.2fms pack=%.2fms (%.1f FPS)\n",
               fno, w, h, fps, fmt_str, preset_name, profile_name,
               cfg.enable_deblock ? "deblock" : "nodeblock",
               cfg.enable_halfpel ? "halfpel" : "fullpel",
               cfg.enable_p_intra ? "p-intra" : "p-only",
               (double)total_bytes / 1024.0,
               fno ? sum_gpu / fno : 0.0,
               fno ? sum_pack / fno : 0.0,
               (fno && (sum_gpu + sum_pack) > 0) ? (1000.0 * fno / (sum_gpu + sum_pack)) : 0.0);
    }

    cu264_enc_destroy(enc);
    free(buf);
    if (!stdin_in) fclose(fi);
    if (!stdout_out) fclose(fo);
    else fflush(fo);
    return rc_status;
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
    int as_nv12 = 0, as_y4m = 0, fps = 30, dev_id = -1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--nv12")) as_nv12 = 1;
        else if (!strcmp(argv[i], "--y4m")) as_y4m = 1;
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) fps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_id = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown decode option '%s'\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!in_path || !out_path) { usage(argv[0]); return 1; }
    if (as_nv12 && as_y4m) {
        fprintf(stderr, "Cannot combine --nv12 and --y4m\n");
        return 1;
    }
    if (fps < 1) fps = 30;

    int stdin_in = (!strcmp(in_path, "-"));
    int stdout_out = (!strcmp(out_path, "-"));
    FILE *fi = stdin_in ? stdin : fopen(in_path, "rb");
    FILE *fo = stdout_out ? stdout : fopen(out_path, "wb");
    if (!fi || !fo) {
        perror("fopen");
        if (fi && !stdin_in) fclose(fi);
        if (fo && !stdout_out) fclose(fo);
        return 1;
    }
    if (stdin_in) set_binary_mode(fi);
    if (stdout_out) set_binary_mode(fo);

    void *dec = cu264_dec_create_device(dev_id);
    if (!dec) {
        fprintf(stderr, "cu264_dec_create failed\n");
        if (!stdin_in) fclose(fi);
        if (!stdout_out) fclose(fo);
        return 1;
    }

    size_t cap = 512u * 1024u, len = 0, pos = 0;
    uint8_t *bs = (uint8_t *)malloc(cap);
    if (!bs) { cu264_dec_destroy(dec); if (!stdin_in) fclose(fi); if (!stdout_out) fclose(fo); return 1; }

    int eof = 0, y4m_hdr_written = 0, frames = 0, rc_status = 0;
    double sum_parse = 0.0, sum_gpu = 0.0;

    for (;;) {
        if (pos > 0) {
            if (len > pos) memmove(bs, bs + pos, len - pos);
            len -= pos;
            pos = 0;
        }

        size_t au_end = 0;
        int have_au = 0;
        for (;;) {
            int got_vcl = 0;
            size_t scan = 0;
            size_t safe_len = eof ? len : ((len > 4) ? (len - 4) : 0);
            int complete = 0;
            while (scan < safe_len) {
                size_t sc_len = 0;
                int sc = find_sc(bs, eof ? len : safe_len, scan, &sc_len);
                if (sc < 0) break;
                size_t hdr_pos = (size_t)sc + sc_len;
                if (hdr_pos >= len) break;
                if (got_vcl) {
                    au_end = (size_t)sc;
                    complete = 1;
                    break;
                }
                uint8_t nt = bs[hdr_pos] & 0x1F;
                if (nt == 1 || nt == 5) got_vcl = 1;
                scan = hdr_pos + 1;
            }
            if (complete) { have_au = 1; break; }
            if (eof) {
                if (got_vcl) { au_end = len; have_au = 1; }
                break;
            }
            if (len + 262144u > cap) {
                cap *= 2u;
                uint8_t *nb = (uint8_t *)realloc(bs, cap);
                if (!nb) { fprintf(stderr, "out of memory\n"); rc_status = 1; break; }
                bs = nb;
            }
            size_t nr = fread(bs + len, 1, cap - len, fi);
            if (nr == 0) {
                if (ferror(fi)) { perror("fread"); rc_status = 1; break; }
                eof = 1;
            } else {
                len += nr;
            }
        }
        if (rc_status != 0 || !have_au) break;

        Cu264DecFrame fr;
        int rc = cu264_dec_decode_au(dec, bs, (int)au_end, &fr);
        if (rc < 0) {
            fprintf(stderr, "decode failed at frame %d\n", frames);
            rc_status = 1;
            break;
        }
        if (rc > 0) {
            if (as_y4m) {
                if (!y4m_hdr_written) {
                    fprintf(fo, "YUV4MPEG2 W%d H%d F%d:1 Ip C420\n", fr.width, fr.height, fps);
                    y4m_hdr_written = 1;
                }
                fwrite("FRAME\n", 1, 6, fo);
            }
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

    if (rc_status == 0) {
        Cu264DecFrame fr;
        for (;;) {
            int frc = cu264_dec_flush(dec, &fr);
            if (frc < 0) {
                fprintf(stderr, "flush failed at frame %d\n", frames);
                rc_status = 1;
                break;
            }
            if (frc == 0) break;
            if (as_y4m) {
                if (!y4m_hdr_written) {
                    fprintf(fo, "YUV4MPEG2 W%d H%d F%d:1 Ip C420\n", fr.width, fr.height, fps);
                    y4m_hdr_written = 1;
                }
                fwrite("FRAME\n", 1, 6, fo);
            }
            if (as_nv12) {
                fwrite(fr.nv12, 1, (size_t)fr.width * fr.height * 3u / 2u, fo);
            } else {
                for (int y = 0; y < fr.height; y++) fwrite(fr.y + (size_t)y * fr.y_stride, 1, (size_t)fr.width, fo);
                for (int y = 0; y < fr.height / 2; y++) fwrite(fr.u + (size_t)y * fr.uv_stride, 1, (size_t)fr.width / 2, fo);
                for (int y = 0; y < fr.height / 2; y++) fwrite(fr.v + (size_t)y * fr.uv_stride, 1, (size_t)fr.width / 2, fo);
            }
            frames++;
            sum_gpu += fr.gpu_ms;
        }
    }

    FILE *msg_out = stdout_out ? stderr : stdout;
    if (rc_status == 0) {
        fprintf(msg_out, "Decoded %d frames: avg parse=%.2fms gpu=%.2fms (%.1f FPS)\n",
               frames,
               frames ? sum_parse / frames : 0.0,
               frames ? sum_gpu / frames : 0.0,
               (frames && (sum_parse + sum_gpu) > 0) ? (1000.0 * frames / (sum_parse + sum_gpu)) : 0.0);
    }

    cu264_dec_destroy(dec);
    free(bs);
    if (!stdin_in) fclose(fi);
    if (!stdout_out) fclose(fo);
    else fflush(fo);
    return rc_status;
}

static void fill_bench_frame(uint8_t *y_buf, uint8_t *uv_buf, int w, int h, int f, int n) {
    size_t uv_sz = (size_t)w * h / 2;
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            y_buf[r * w + c] = (uint8_t)(((c + f * 3) ^ (r + f)) & 0xFF);
        }
    }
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
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double sorted_pct(const double *sorted, int count, double p) {
    if (count <= 0) return 0.0;
    int idx = (int)(p * (double)(count - 1) + 0.5);
    if (idx < 0) idx = 0;
    if (idx >= count) idx = count - 1;
    return sorted[idx];
}

static int cmd_bench(int argc, char **argv) {
    int w = 1280, h = 720, n = 120, fps = 60, bitrate = 5000, dev_id = -1, zero_copy = 0, pacing = 0;
    const char *preset_name = "medium", *profile_name = "baseline";
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-w") && i + 1 < argc) w = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") && i + 1 < argc) h = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) fps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bitrate") && i + 1 < argc) bitrate = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) preset_name = argv[++i];
        else if (!strcmp(argv[i], "--profile") && i + 1 < argc) profile_name = argv[++i];
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--zero-copy")) zero_copy = 1;
        else if (!strcmp(argv[i], "--pacing") || !strcmp(argv[i], "--livestream")) pacing = 1;
        else { fprintf(stderr, "Unknown bench option '%s'\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (n <= 0 || fps <= 0 || bitrate < 200) {
        fprintf(stderr, "Invalid bench parameters (n=%d, fps=%d, bitrate=%d)\n", n, fps, bitrate);
        return 1;
    }
    char gname[128] = {0};
    if (!cu264_probe_device(dev_id, gname, sizeof(gname))) { fprintf(stderr, "CUDA GPU unavailable\n"); return 1; }

    Cu264EncConfig cfg;
    cu264_enc_config_default(&cfg, w, h, fps, bitrate);
    cfg.device_id = dev_id;
    if (cu264_enc_config_preset(&cfg, preset_name) != 0) {
        fprintf(stderr, "Unknown --preset '%s' (supported: ultrafast, superfast, veryfast, faster, fast, medium, slow)\n", preset_name);
        return 1;
    }
    if (cu264_enc_config_profile(&cfg, profile_name) != 0) {
        fprintf(stderr, "Unsupported --profile '%s' (supported: baseline, main, high)\n", profile_name);
        return 1;
    }
    void *enc = cu264_enc_create(&cfg);
    void *dec = cu264_dec_create_device(dev_id);
    if (!enc || !dec) { fprintf(stderr, "context creation failed\n"); return 1; }

    size_t y_sz = (size_t)w * h, uv_sz = y_sz / 2;
    uint8_t *y_buf = (uint8_t *)malloc(y_sz);
    uint8_t *uv_buf = (uint8_t *)malloc(uv_sz);
    double *enc_ms_arr = pacing ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *enc_gpu_arr = pacing ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *enc_pack_arr = pacing ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    int *frame_bytes_arr = pacing ? (int *)malloc((size_t)n * sizeof(int)) : NULL;
    int *frame_idr_arr = pacing ? (int *)malloc((size_t)n * sizeof(int)) : NULL;
    if (!y_buf || !uv_buf || (pacing && (!enc_ms_arr || !enc_gpu_arr || !enc_pack_arr || !frame_bytes_arr || !frame_idr_arr))) {
        fprintf(stderr, "bench host allocation failed\n");
        free(enc_ms_arr); free(enc_gpu_arr); free(enc_pack_arr);
        free(frame_bytes_arr); free(frame_idr_arr);
        free(y_buf); free(uv_buf);
        cu264_dec_destroy(dec);
        cu264_enc_destroy(enc);
        return 1;
    }

    void *seed_dec[3] = {NULL, NULL, NULL};
    Cu264DecDevFrame seed_df[3];
    if (zero_copy) {
        Cu264EncConfig scfg;
        cu264_enc_config_default(&scfg, w, h, fps, 20000);
        scfg.device_id = dev_id;
        void *senc = cu264_enc_create(&scfg);
        if (!senc) { fprintf(stderr, "seed enc failed\n"); return 1; }
        for (int k = 0; k < 3; k++) {
            seed_dec[k] = cu264_dec_create_device(dev_id);
            fill_bench_frame(y_buf, uv_buf, w, h, k * 2, 2);
            const uint8_t *sau = NULL;
            Cu264EncStats ses;
            if (!seed_dec[k] || cu264_enc_encode_nv12(senc, y_buf, w, uv_buf, w, 1, &sau, &ses) != 0 ||
                cu264_dec_decode_au_device(seed_dec[k], sau, ses.bytes, &seed_df[k]) != 1) {
                fprintf(stderr, "zero-copy seed init failed\n"); return 1;
            }
        }
        cu264_enc_destroy(senc);
    }

    double egpu = 0.0, epack = 0.0, dparse = 0.0, dgpu = 0.0;
    size_t total_bytes = 0;

    for (int f = 0; f < n; f++) {
        const uint8_t *au = NULL;
        Cu264EncStats es;
        if (zero_copy) {
            const Cu264DecDevFrame *sf = &seed_df[f % 3];
            Cu264DevInput in;
            memset(&in, 0, sizeof(in));
            in.pix_fmt = CU264_FMT_NV12;
            in.planes[0] = sf->nv12;
            in.planes[1] = sf->nv12 + (uint64_t)sf->nv12_stride * (uint64_t)sf->height;
            in.strides[0] = sf->nv12_stride;
            in.strides[1] = sf->nv12_stride;
            if (cu264_enc_encode_device(enc, &in, 0, &au, &es) != 0) {
                fprintf(stderr, "zero-copy encode failed %d\n", f); return 1;
            }
            Cu264DecDevFrame df;
            if (cu264_dec_decode_au_device(dec, au, es.bytes, &df) != 1 || df.width != w || df.height != h) {
                fprintf(stderr, "zero-copy decode failed %d\n", f); return 1;
            }
            if (f >= 2) {
                egpu += es.gpu_ms; epack += es.pack_ms;
                dparse += df.parse_ms; dgpu += df.gpu_ms;
            }
        } else {
            fill_bench_frame(y_buf, uv_buf, w, h, f, n);
            if (cu264_enc_encode_nv12(enc, y_buf, w, uv_buf, w, 0, &au, &es) != 0) {
                fprintf(stderr, "encode failed %d\n", f); return 1;
            }
            Cu264DecFrame df;
            if (cu264_dec_decode_au(dec, au, es.bytes, &df) != 1 || df.width != w || df.height != h) {
                fprintf(stderr, "decode failed %d\n", f); return 1;
            }
            if (f >= 2) {
                egpu += es.gpu_ms; epack += es.pack_ms;
                dparse += df.parse_ms; dgpu += df.gpu_ms;
            }
        }
        if (pacing) {
            enc_gpu_arr[f] = es.gpu_ms;
            enc_pack_arr[f] = es.pack_ms;
            enc_ms_arr[f] = es.gpu_ms + es.pack_ms;
            frame_bytes_arr[f] = es.bytes;
            frame_idr_arr[f] = es.is_idr;
        }
        total_bytes += (size_t)es.bytes;
    }

    int wn = (n > 2) ? (n - 2) : n;
    printf("GPU: %s (%dx%d @ %dfps x %d frames, target=%d kbps, preset=%s, profile=%s%s)\n",
           gname, w, h, fps, n, bitrate, preset_name, profile_name, zero_copy ? ", zero-copy" : "");
    printf("Encode v2: GPU=%.2fms + CAVLC=%.2fms = %.2fms/frame (%.1f FPS) | %.1f kbps\n",
           egpu / wn, epack / wn, (egpu + epack) / wn, 1000.0 * wn / (egpu + epack),
           (total_bytes * 8.0) / ((double)n / (double)fps) / 1000.0);
    printf("Decode v1: Parse=%.2fms + GPU=%.2fms = %.2fms/frame (%.1f FPS)\n",
           dparse / wn, dgpu / wn, (dparse + dgpu) / wn, 1000.0 * wn / (dparse + dgpu));

    if (pacing) {
        int start = (n > 1) ? 1 : 0;
        int sn = n - start;
        double *sorted = (double *)malloc((size_t)sn * sizeof(double));
        if (sorted) {
            double budget = 1000.0 / (double)fps;
            int over_1x = 0, over_2x = 0, idr_cnt = 0, p_cnt = 0;
            double idr_sum = 0.0, idr_max = 0.0, p_sum = 0.0, p_max = 0.0;
            for (int f = start; f < n; f++) {
                double ms = enc_ms_arr[f];
                sorted[f - start] = ms;
                if (ms > budget) over_1x++;
                if (ms > budget * 2.0) over_2x++;
                if (frame_idr_arr[f]) {
                    idr_sum += ms;
                    if (ms > idr_max) idr_max = ms;
                    idr_cnt++;
                } else {
                    p_sum += ms;
                    if (ms > p_max) p_max = ms;
                    p_cnt++;
                }
            }
            qsort(sorted, (size_t)sn, sizeof(double), cmp_double_asc);
            double min_wkbps = 0.0, max_wkbps = 0.0;
            if (n >= fps) {
                size_t win_bytes = 0;
                for (int f = 0; f < fps; f++) win_bytes += (size_t)frame_bytes_arr[f];
                min_wkbps = max_wkbps = (double)win_bytes * 8.0 / 1000.0;
                for (int f = fps; f < n; f++) {
                    win_bytes += (size_t)frame_bytes_arr[f] - (size_t)frame_bytes_arr[f - fps];
                    double wk = (double)win_bytes * 8.0 / 1000.0;
                    if (wk < min_wkbps) min_wkbps = wk;
                    if (wk > max_wkbps) max_wkbps = wk;
                }
            } else {
                min_wkbps = max_wkbps = (total_bytes * 8.0) / ((double)n / (double)fps) / 1000.0;
            }
            printf("Pacing (f>=%d): p50=%.2fms p95=%.2fms p99=%.2fms max=%.2fms | f0=%.2fms | "
                   ">%.1fms:%d/%d >%.1fms:%d/%d | CBR_1s=[%.0f..%.0f] kbps\n",
                   start,
                   sorted_pct(sorted, sn, 0.50), sorted_pct(sorted, sn, 0.95),
                   sorted_pct(sorted, sn, 0.99), sorted[sn - 1], enc_ms_arr[0],
                   budget, over_1x, sn, budget * 2.0, over_2x, sn, min_wkbps, max_wkbps);
            printf("Breakdown: P(n=%d) avg=%.2fms max=%.2fms | Periodic_IDR(n=%d) avg=%.2fms max=%.2fms\n",
                   p_cnt, p_cnt ? (p_sum / p_cnt) : 0.0, p_max,
                   idr_cnt, idr_cnt ? (idr_sum / idr_cnt) : 0.0, idr_max);
            free(sorted);
        }
        free(enc_ms_arr); free(enc_gpu_arr); free(enc_pack_arr);
        free(frame_bytes_arr); free(frame_idr_arr);
    }

    for (int k = 0; k < 3; k++) if (seed_dec[k]) cu264_dec_destroy(seed_dec[k]);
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
    if (argc == 2 && (!strcmp(argv[1], "-V") || !strcmp(argv[1], "--version"))) {
        print_version();
        return 0;
    }
    if (!strcmp(argv[1], "probe")) return cmd_probe(argc, argv);
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
    usage(argv[0]);
    return 1;
}
