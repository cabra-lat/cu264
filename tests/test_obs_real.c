/*
 * Non-mocked integration test verifying plugins/obs/obs-cu264.{so,dll} against
 * real libobs (libobs.so on Linux, obs.dll via obs.lib on Windows).
 *
 * Calls real obs_startup -> obs_open_module -> obs_init_module ->
 * obs_enum_encoder_types / obs_encoder_get_display_name / obs_get_encoder_caps /
 * obs_encoder_defaults / obs_get_encoder_properties -> obs_shutdown.
 *
 * Copyright (C) 2026 cabra-lat
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifdef _MSC_VER
#  define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <obs.h>

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

int main(int argc, char **argv) {
    const char *mod_path = (argc > 1) ? argv[1] : "./plugins/obs/obs-cu264.so";

    REQUIRE(obs_startup("en-US", NULL, NULL));

    obs_module_t *mod = NULL;
    int rc = obs_open_module(&mod, mod_path, NULL);
    REQUIRE(rc == MODULE_SUCCESS && mod != NULL);
    REQUIRE(obs_init_module(mod) == true);

    const char *id = NULL;
    int found = 0;
    int found_soft = 0;
    for (size_t i = 0; obs_enum_encoder_types(i, &id); i++) {
        if (id && strcmp(id, "cu264_h264") == 0) found = 1;
        if (id && strcmp(id, "cu264_h264_soft") == 0) found_soft = 1;
    }
    REQUIRE(found == 1 && found_soft == 1);

    const char *disp = obs_encoder_get_display_name("cu264_h264");
    REQUIRE(disp != NULL && strcmp(disp, "cu264 H.264 (CUDA Compute)") == 0);
    uint32_t caps = obs_get_encoder_caps("cu264_h264");
    REQUIRE((caps & OBS_ENCODER_CAP_DYN_BITRATE) != 0);
    REQUIRE((caps & OBS_ENCODER_CAP_PASS_TEXTURE) != 0);
    uint32_t soft_caps = obs_get_encoder_caps("cu264_h264_soft");
    REQUIRE((soft_caps & OBS_ENCODER_CAP_DYN_BITRATE) != 0);
    REQUIRE((soft_caps & OBS_ENCODER_CAP_INTERNAL) != 0);

    obs_data_t *defs = obs_encoder_defaults("cu264_h264");
    REQUIRE(defs != NULL);
    REQUIRE(obs_data_get_int(defs, "bitrate") == 6000);
    REQUIRE(obs_data_get_int(defs, "keyint_sec") == 2);
    REQUIRE(obs_data_get_int(defs, "device_id") == -1);
    const char *def_preset = obs_data_get_string(defs, "preset");
    REQUIRE(def_preset != NULL && strcmp(def_preset, "superfast") == 0);
    const char *def_profile = obs_data_get_string(defs, "profile");
    REQUIRE(def_profile != NULL && strcmp(def_profile, "baseline") == 0);
    obs_data_release(defs);

    obs_properties_t *props = obs_get_encoder_properties("cu264_h264");
    REQUIRE(props != NULL);
    REQUIRE(obs_properties_get(props, "bitrate") != NULL);
    REQUIRE(obs_properties_get(props, "keyint_sec") != NULL);
    REQUIRE(obs_properties_get(props, "device_id") != NULL);
    obs_property_t *preset_prop = obs_properties_get(props, "preset");
    REQUIRE(preset_prop != NULL);
    REQUIRE(obs_property_get_type(preset_prop) == OBS_PROPERTY_LIST);
    const char *p0 = obs_property_list_item_string(preset_prop, 0);
    const char *p1 = obs_property_list_item_string(preset_prop, 1);
    REQUIRE(p0 != NULL && strcmp(p0, "ultrafast") == 0);
    REQUIRE(p1 != NULL && strcmp(p1, "superfast") == 0);
    obs_property_t *prof_prop = obs_properties_get(props, "profile");
    REQUIRE(prof_prop != NULL);
    REQUIRE(obs_property_get_type(prof_prop) == OBS_PROPERTY_LIST);
    const char *pr0 = obs_property_list_item_string(prof_prop, 0);
    const char *pr1 = obs_property_list_item_string(prof_prop, 1);
    REQUIRE(pr0 != NULL && strcmp(pr0, "baseline") == 0);
    REQUIRE(pr1 != NULL && strcmp(pr1, "main") == 0);
    obs_properties_destroy(props);

    obs_shutdown();
    printf("[PASS] real_libobs: %s registered cu264_h264 cleanly in real libobs!\n", mod_path);
    return 0;
}
