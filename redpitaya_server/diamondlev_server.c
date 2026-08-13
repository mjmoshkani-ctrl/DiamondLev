/*
 * DiamondLev native Red Pitaya board server.
 *
 * Direct-FPGA scope acquisition is modeled on PyRPL:
 *   - Scope registers at 0x40100000
 *   - CH1 buffer at offset 0x10000
 *   - CH2 buffer at offset 0x20000
 *   - 2^14 samples per channel, signed 14-bit, normalized by 2^13
 *
 * Commands, newline terminated:
 *   PING
 *   IDN
 *   STATUS
 *   READ_SCOPE decimation length channels
 *   READ_TRIGGERED_SCOPE decimation length channels source level_v pretrigger timeout_ms mode
 *   START_STREAM decimation channels chunk_length
 *   STOP_STREAM
 *   READ_STREAM chunk_length channels
 *   READ_STREAM_META chunk_length channels
 *   READ_STREAM_NEXT max_length channels
 *   READ_FFT length channels window
 *   READ_LOCKIN input frequency_hz bandwidth_hz phase_deg gain [reference] [cycles]
 *   SET_ASG output waveform frequency_hz amplitude_v offset_v phase_deg
 *   STOP_ASG output
 *   SAFE_SHUTDOWN
 *   SET_DIO pin state
 *   GET_DIO pin
 *   GET_AIN channel -> "AINn volts raw=count"
 *
 * Binary frame:
 *   magic      4 bytes   "DLV1"
 *   length     uint32    samples per enabled channel, little endian
 *   channels   uint32    channel bitmask, bit0=IN1, bit1=IN2
 *   payload    float32   channel-major samples: IN1, then IN2
 *
 * Stream frame:
 *   magic      4 bytes   "DLS1"
 *   length     uint32    samples per enabled channel, little endian
 *   channels   uint32    channel bitmask, bit0=IN1, bit1=IN2
 *   end_index  uint64    continuous decimated FPGA sample index of last sample
 *   payload    float32   channel-major samples: IN1, then IN2
 */

#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include <rp.h>

#define DLV_DEFAULT_PORT 2222
#define DLV_SERVER_VERSION "0.4.1"
#define DLV_MAX_LINE 256
#define DLV_SCOPE_LEN 16384u
#define DLV_SCOPE_MAX_LENGTH 16384u
#define DLV_ADC_CLOCK_HZ 125000000.0
#define DLV_MAGIC "DLV1"
#define DLV_STREAM_MAGIC "DLS1"
#define DLV_CLIENT_TIMEOUT_S 10

#define SCOPE_BASE_ADDR 0x40100000u
#define SCOPE_MAP_SIZE  0x00030000u

#define SCOPE_REG_CTRL             0x00000u
#define SCOPE_REG_TRIGGER_SOURCE   0x00004u
#define SCOPE_REG_TRIGGER_DELAY    0x00010u
#define SCOPE_REG_DECIMATION       0x00014u
#define SCOPE_REG_WRITE_PTR_CUR    0x00018u
#define SCOPE_REG_WRITE_PTR_TRIG   0x0001Cu
#define SCOPE_REG_AVERAGE          0x00028u
#define SCOPE_BUF_CH1              0x10000u
#define SCOPE_BUF_CH2              0x20000u

#define CTRL_TRIGGER_ARMED_BIT     0u
#define CTRL_RESET_STATE_BIT       1u
#define CTRL_TRIGGER_DELAY_BIT     2u

#define TRIG_OFF       0u
#define TRIG_IMMEDIATE 1u

#define LOG(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); } while (0)

static volatile sig_atomic_t g_running = 1;
static volatile sig_atomic_t g_server_fd = -1;

static pthread_mutex_t g_hw_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_mem_fd = -1;
static volatile uint32_t *g_scope = NULL;

typedef struct {
    int running;
    uint32_t decimation;
    uint32_t channels;
    uint32_t chunk_length;
    uint32_t last_write_ptr;
    uint64_t sample_counter;
    struct timespec last_pointer_time;
    int timing_valid;
} stream_state_t;

typedef struct {
    int running;
    double frequency_hz;
    double phase_deg;
    uint64_t start_sample;
    int sample_origin_valid;
} asg_state_t;

static stream_state_t g_stream = {0, 64, 3, 2048, 0, 0, {0, 0}, 0};
static asg_state_t g_asg[2] = {
    {0, 0.0, 0.0, 0, 0},
    {0, 0.0, 0.0, 0, 0},
};

static double timespec_seconds(const struct timespec *value) {
    return (double)value->tv_sec + (double)value->tv_nsec * 1e-9;
}

/* Extend the 14-bit FPGA scope write pointer into a continuous decimated
 * sample count. CLOCK_MONOTONIC is used only to resolve how many complete
 * buffer wraps occurred; phase is calculated from the FPGA sample count.
 * Consequently host/FPGA clock drift cannot accumulate as lock-in phase. */
static uint64_t update_stream_sample_counter(uint32_t write_ptr) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    write_ptr %= DLV_SCOPE_LEN;

    if (!g_stream.timing_valid) {
        g_stream.last_write_ptr = write_ptr;
        g_stream.sample_counter = 0u;
        g_stream.last_pointer_time = now;
        g_stream.timing_valid = 1;
        return g_stream.sample_counter;
    }

    const uint32_t modulo_delta =
        (write_ptr + DLV_SCOPE_LEN - g_stream.last_write_ptr) % DLV_SCOPE_LEN;
    const double elapsed_s = std::max(
        0.0,
        timespec_seconds(&now) - timespec_seconds(&g_stream.last_pointer_time)
    );
    const double sample_rate_hz =
        DLV_ADC_CLOCK_HZ / (double)g_stream.decimation;
    const double expected_delta = elapsed_s * sample_rate_hz;
    long long wraps = llround(
        (expected_delta - (double)modulo_delta) / (double)DLV_SCOPE_LEN
    );
    if (wraps < 0) wraps = 0;
    const uint64_t delta = (uint64_t)modulo_delta +
        (uint64_t)wraps * (uint64_t)DLV_SCOPE_LEN;

    g_stream.sample_counter += delta;
    g_stream.last_write_ptr = write_ptr;
    g_stream.last_pointer_time = now;
    return g_stream.sample_counter;
}

static void handle_signal(int signum) {
    (void)signum;
    g_running = 0;
    if (g_server_fd >= 0) {
        close((int)g_server_fd);
        g_server_fd = -1;
    }
}

static int write_all(int fd, const void *buffer, size_t length) {
    const unsigned char *ptr = (const unsigned char *)buffer;
    while (length > 0) {
        ssize_t written = send(fd, ptr, length, MSG_NOSIGNAL);
        if (written < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (written == 0) return -1;
        ptr += written;
        length -= (size_t)written;
    }
    return 0;
}

static int write_text(int fd, const char *text) {
    return write_all(fd, text, strlen(text));
}

static void configure_client_socket(int fd) {
    int yes = 1;
    struct timeval timeout;
    timeout.tv_sec = DLV_CLIENT_TIMEOUT_S;
    timeout.tv_usec = 0;

    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}

static int read_line(int fd, char *buffer, size_t capacity) {
    size_t pos = 0;
    while (pos + 1 < capacity) {
        char c = '\0';
        ssize_t n = recv(fd, &c, 1, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return 0;
        if (c == '\n') break;
        if (c != '\r') buffer[pos++] = c;
    }
    buffer[pos] = '\0';
    return (int)pos;
}

static uint32_t clamp_u32(uint32_t value, uint32_t minimum, uint32_t maximum) {
    if (value < minimum) return minimum;
    if (value > maximum) return maximum;
    return value;
}

static int init_scope_mmap(char *error, size_t error_size) {
    if (g_scope != NULL) return 0;

    g_mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (g_mem_fd < 0) {
        snprintf(error, error_size, "open /dev/mem failed: %s", strerror(errno));
        return -1;
    }

    void *mapped = mmap(NULL, SCOPE_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, g_mem_fd, SCOPE_BASE_ADDR);
    if (mapped == MAP_FAILED) {
        snprintf(error, error_size, "mmap scope failed: %s", strerror(errno));
        close(g_mem_fd);
        g_mem_fd = -1;
        return -1;
    }

    g_scope = (volatile uint32_t *)mapped;
    return 0;
}

static void release_scope_mmap(void) {
    if (g_scope != NULL) {
        munmap((void *)g_scope, SCOPE_MAP_SIZE);
        g_scope = NULL;
    }
    if (g_mem_fd >= 0) {
        close(g_mem_fd);
        g_mem_fd = -1;
    }
}

static inline uint32_t scope_read(uint32_t offset) {
    return g_scope[offset / 4u];
}

static inline void scope_write(uint32_t offset, uint32_t value) {
    g_scope[offset / 4u] = value;
}

static void scope_set_bit(uint32_t offset, uint32_t bit, bool value) {
    uint32_t reg = scope_read(offset);
    if (value) reg |= (1u << bit);
    else reg &= ~(1u << bit);
    scope_write(offset, reg);
}

static float scope_read_sample_v(uint32_t buffer_offset, uint32_t index) {
    uint32_t raw = scope_read(buffer_offset + 4u * (index % DLV_SCOPE_LEN)) & 0x3FFFu;
    int32_t signed_raw = (raw >= 8192u) ? ((int32_t)raw - 16384) : (int32_t)raw;
    return (float)signed_raw / 8192.0f;
}

static void scope_reset_state_machine(void) {
    scope_set_bit(SCOPE_REG_CTRL, CTRL_RESET_STATE_BIT, true);
    usleep(1000);
    scope_set_bit(SCOPE_REG_CTRL, CTRL_RESET_STATE_BIT, false);
    usleep(1000);
}

static int wait_scope_ready(char *error, size_t error_size) {
    const int timeout_ms = 2500;
    for (int i = 0; i < timeout_ms; ++i) {
        uint32_t ctrl = scope_read(SCOPE_REG_CTRL);
        bool armed = (ctrl & (1u << CTRL_TRIGGER_ARMED_BIT)) != 0u;
        bool delay_running = (ctrl & (1u << CTRL_TRIGGER_DELAY_BIT)) != 0u;
        if (!armed && !delay_running) return 0;
        usleep(1000);
    }
    snprintf(error, error_size, "scope trigger/delay timeout");
    return -1;
}

static void log_channel_stats(const char *label, const float *data, uint32_t length) {
    if (data == NULL || length == 0) return;
    float min_v = data[0];
    float max_v = data[0];
    double sum = 0.0;
    for (uint32_t i = 0; i < length; ++i) {
        float v = data[i];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum += (double)v;
    }
    LOG("%s: min=%g max=%g mean=%g", label, (double)min_v, (double)max_v, sum / (double)length);
}

static int send_scope_frame(int fd, const float *ch1, const float *ch2, uint32_t length, uint32_t channels) {
    unsigned char header[12];
    memcpy(header, DLV_MAGIC, 4);
    memcpy(header + 4, &length, sizeof(uint32_t));
    memcpy(header + 8, &channels, sizeof(uint32_t));

    if (write_all(fd, header, sizeof(header)) < 0) return -1;
    if ((channels & 0x1u) && write_all(fd, ch1, sizeof(float) * length) < 0) return -1;
    if ((channels & 0x2u) && write_all(fd, ch2, sizeof(float) * length) < 0) return -1;
    return 0;
}

static int send_stream_frame(
    int fd,
    const float *ch1,
    const float *ch2,
    uint32_t length,
    uint32_t channels,
    uint64_t end_sample_index
) {
    unsigned char header[20];
    memcpy(header, DLV_STREAM_MAGIC, 4);
    memcpy(header + 4, &length, sizeof(uint32_t));
    memcpy(header + 8, &channels, sizeof(uint32_t));
    memcpy(header + 12, &end_sample_index, sizeof(uint64_t));

    if (write_all(fd, header, sizeof(header)) < 0) return -1;
    if ((channels & 0x1u) && write_all(fd, ch1, sizeof(float) * length) < 0) return -1;
    if ((channels & 0x2u) && write_all(fd, ch2, sizeof(float) * length) < 0) return -1;
    return 0;
}

static int acquire_scope(uint32_t decimation, uint32_t length, uint32_t channels, float *ch1, float *ch2, char *error, size_t error_size) {
    if (init_scope_mmap(error, error_size) != 0) return -1;

    if (g_stream.running) {
        g_stream.running = 0;
    }

    scope_write(SCOPE_REG_DECIMATION, decimation);
    scope_write(SCOPE_REG_AVERAGE, 0u);
    scope_write(SCOPE_REG_TRIGGER_DELAY, DLV_SCOPE_LEN);
    scope_reset_state_machine();

    scope_set_bit(SCOPE_REG_CTRL, CTRL_TRIGGER_ARMED_BIT, true);
    scope_write(SCOPE_REG_TRIGGER_SOURCE, TRIG_IMMEDIATE);

    if (wait_scope_ready(error, error_size) != 0) return -1;

    uint32_t trigger_ptr = scope_read(SCOPE_REG_WRITE_PTR_TRIG) % DLV_SCOPE_LEN;
    uint32_t delay = scope_read(SCOPE_REG_TRIGGER_DELAY) % DLV_SCOPE_LEN;
    uint32_t first = (trigger_ptr + delay + 1u) % DLV_SCOPE_LEN;

    for (uint32_t i = 0; i < length; ++i) {
        uint32_t src = (first + i) % DLV_SCOPE_LEN;
        if (channels & 0x1u) ch1[i] = scope_read_sample_v(SCOPE_BUF_CH1, src);
        if (channels & 0x2u) ch2[i] = scope_read_sample_v(SCOPE_BUF_CH2, src);
    }

    LOG("READ_SCOPE direct decimation=%u length=%u channels=%u trigger_ptr=%u first=%u", decimation, length, channels, trigger_ptr, first);
    if (channels & 0x1u) log_channel_stats("READ_SCOPE IN1", ch1, length);
    if (channels & 0x2u) log_channel_stats("READ_SCOPE IN2", ch2, length);
    return 0;
}


static int trigger_source_from_name(
    const char *source,
    rp_acq_trig_src_t *trigger_source,
    rp_channel_trigger_t *trigger_channel
) {
    if (strcmp(source, "immediately") == 0 || strcmp(source, "now") == 0) {
        *trigger_source = RP_TRIG_SRC_NOW;
        *trigger_channel = RP_T_CH_1;
        return 0;
    }
    if (strcmp(source, "ch1_positive_edge") == 0 || strcmp(source, "in1_rising") == 0) {
        *trigger_source = RP_TRIG_SRC_CHA_PE;
        *trigger_channel = RP_T_CH_1;
        return 0;
    }
    if (strcmp(source, "ch1_negative_edge") == 0 || strcmp(source, "in1_falling") == 0) {
        *trigger_source = RP_TRIG_SRC_CHA_NE;
        *trigger_channel = RP_T_CH_1;
        return 0;
    }
    if (strcmp(source, "ch2_positive_edge") == 0 || strcmp(source, "in2_rising") == 0) {
        *trigger_source = RP_TRIG_SRC_CHB_PE;
        *trigger_channel = RP_T_CH_2;
        return 0;
    }
    if (strcmp(source, "ch2_negative_edge") == 0 || strcmp(source, "in2_falling") == 0) {
        *trigger_source = RP_TRIG_SRC_CHB_NE;
        *trigger_channel = RP_T_CH_2;
        return 0;
    }
    return -1;
}

static int acquire_triggered_scope(
    uint32_t decimation,
    uint32_t length,
    uint32_t channels,
    const char *source,
    float level_v,
    float pretrigger_fraction,
    uint32_t timeout_ms,
    bool auto_mode,
    float *ch1,
    float *ch2,
    char *error,
    size_t error_size
) {
    if (init_scope_mmap(error, error_size) != 0) return -1;

    rp_acq_trig_src_t trigger_source;
    rp_channel_trigger_t trigger_channel;
    if (trigger_source_from_name(source, &trigger_source, &trigger_channel) != 0) {
        snprintf(error, error_size, "invalid trigger source: %s", source);
        return -1;
    }

    if (pretrigger_fraction < 0.0f) pretrigger_fraction = 0.0f;
    if (pretrigger_fraction > 0.95f) pretrigger_fraction = 0.95f;
    length = clamp_u32(length, 1u, DLV_SCOPE_MAX_LENGTH);
    timeout_ms = clamp_u32(timeout_ms, 10u, 30000u);

    g_stream.running = 0;
    scope_set_bit(SCOPE_REG_CTRL, CTRL_TRIGGER_ARMED_BIT, false);
    scope_write(SCOPE_REG_TRIGGER_SOURCE, TRIG_OFF);

    int rc = rp_AcqReset();
    if (rc != RP_OK) {
        snprintf(error, error_size, "rp_AcqReset failed rc=%d", rc);
        return -1;
    }
    rc = rp_AcqSetDecimationFactor(decimation);
    if (rc != RP_OK) {
        snprintf(error, error_size, "rp_AcqSetDecimationFactor failed rc=%d", rc);
        return -1;
    }
    rc = rp_AcqSetTriggerLevel(trigger_channel, level_v);
    if (rc != RP_OK) {
        snprintf(error, error_size, "rp_AcqSetTriggerLevel failed rc=%d", rc);
        return -1;
    }
    rc = rp_AcqSetTriggerDelay(0);
    if (rc != RP_OK) {
        snprintf(error, error_size, "rp_AcqSetTriggerDelay failed rc=%d", rc);
        return -1;
    }

    scope_write(SCOPE_REG_AVERAGE, 0u);
    rc = rp_AcqStart();
    if (rc != RP_OK) {
        snprintf(error, error_size, "rp_AcqStart failed rc=%d", rc);
        return -1;
    }

    double sample_rate = DLV_ADC_CLOCK_HZ / (double)decimation;
    double prefill_s = ((double)length * (double)pretrigger_fraction) / sample_rate;
    if (prefill_s > 0.0) {
        useconds_t prefill_us = (useconds_t)(prefill_s * 1.0e6);
        if (prefill_us > 200000u) prefill_us = 200000u;
        usleep(prefill_us);
    }

    rc = rp_AcqSetTriggerSrc(trigger_source);
    if (rc != RP_OK) {
        rp_AcqStop();
        snprintf(error, error_size, "rp_AcqSetTriggerSrc failed rc=%d", rc);
        return -1;
    }

    bool triggered = false;
    for (uint32_t elapsed = 0; elapsed < timeout_ms; ++elapsed) {
        rp_acq_trig_state_t state = RP_TRIG_STATE_WAITING;
        rc = rp_AcqGetTriggerState(&state);
        if (rc != RP_OK) {
            rp_AcqStop();
            snprintf(error, error_size, "rp_AcqGetTriggerState failed rc=%d", rc);
            return -1;
        }
        if (state == RP_TRIG_STATE_TRIGGERED) {
            triggered = true;
            break;
        }
        usleep(1000);
    }

    if (!triggered && auto_mode) {
        rc = rp_AcqSetTriggerSrc(RP_TRIG_SRC_NOW);
        if (rc == RP_OK) {
            for (uint32_t elapsed = 0; elapsed < 100u; ++elapsed) {
                rp_acq_trig_state_t state = RP_TRIG_STATE_WAITING;
                rp_AcqGetTriggerState(&state);
                if (state == RP_TRIG_STATE_TRIGGERED) {
                    triggered = true;
                    break;
                }
                usleep(1000);
            }
        }
    }

    if (!triggered) {
        rp_AcqStop();
        snprintf(error, error_size, "trigger timeout");
        return -1;
    }

    bool fill_state = false;
    for (uint32_t elapsed = 0; elapsed < timeout_ms; ++elapsed) {
        rc = rp_AcqGetBufferFillState(&fill_state);
        if (rc != RP_OK) {
            rp_AcqStop();
            snprintf(error, error_size, "rp_AcqGetBufferFillState failed rc=%d", rc);
            return -1;
        }
        if (fill_state) break;
        usleep(1000);
    }

    uint32_t trigger_ptr = 0u;
    rc = rp_AcqGetWritePointerAtTrig(&trigger_ptr);
    if (rc != RP_OK) {
        rp_AcqStop();
        snprintf(error, error_size,
                 "rp_AcqGetWritePointerAtTrig failed rc=%d", rc);
        return -1;
    }
    trigger_ptr %= DLV_SCOPE_LEN;

    rp_AcqStop();

    uint32_t pretrigger_samples =
        (uint32_t)((double)length * (double)pretrigger_fraction);
    if (pretrigger_samples >= length) pretrigger_samples = length - 1u;
    uint32_t first =
        (trigger_ptr + DLV_SCOPE_LEN - pretrigger_samples) % DLV_SCOPE_LEN;

    /* Let librp handle circular-buffer wrap and ADC conversion.  Reading the
     * mapped FPGA buffer directly here previously returned frames with the
     * trigger edge displaced to the end (or split at the wrap boundary). */
    if (channels & 0x1u) {
        uint32_t read_size = length;
        rc = rp_AcqGetDataV(RP_CH_1, first, &read_size, ch1);
        if (rc != RP_OK || read_size != length) {
            snprintf(error, error_size,
                     "rp_AcqGetDataV IN1 failed rc=%d samples=%u/%u",
                     rc, read_size, length);
            return -1;
        }
    }
    if (channels & 0x2u) {
        uint32_t read_size = length;
        rc = rp_AcqGetDataV(RP_CH_2, first, &read_size, ch2);
        if (rc != RP_OK || read_size != length) {
            snprintf(error, error_size,
                     "rp_AcqGetDataV IN2 failed rc=%d samples=%u/%u",
                     rc, read_size, length);
            return -1;
        }
    }

    LOG(
        "READ_TRIGGERED_SCOPE decimation=%u length=%u channels=%u source=%s "
        "level=%g pretrigger=%g timeout_ms=%u auto=%d trigger_ptr=%u first=%u",
        decimation, length, channels, source, (double)level_v,
        (double)pretrigger_fraction, timeout_ms, auto_mode ? 1 : 0,
        trigger_ptr, first
    );
    return 0;
}

static int handle_read_triggered_scope(int fd, const char *args) {
    uint32_t decimation = 64u;
    uint32_t length = 2048u;
    uint32_t channels = 3u;
    char source[64] = "ch1_positive_edge";
    double level_v = 0.0;
    double pretrigger = 0.30;
    uint32_t timeout_ms = 1000u;
    char mode[16] = "auto";
    char error[256];

    int count = sscanf(
        args,
        "%u %u %u %63s %lf %lf %u %15s",
        &decimation,
        &length,
        &channels,
        source,
        &level_v,
        &pretrigger,
        &timeout_ms,
        mode
    );
    if (count != 8) {
        return write_text(
            fd,
            "ERR usage: READ_TRIGGERED_SCOPE decimation length channels "
            "source level_v pretrigger timeout_ms mode\n"
        );
    }

    decimation = clamp_u32(decimation, 1u, 65536u);
    length = clamp_u32(length, 1u, DLV_SCOPE_MAX_LENGTH);
    channels &= 0x3u;
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");

    float *ch1 = (float *)calloc(length, sizeof(float));
    float *ch2 = (float *)calloc(length, sizeof(float));
    if (!ch1 || !ch2) {
        free(ch1);
        free(ch2);
        return write_text(fd, "ERR out of memory\n");
    }

    bool auto_mode = strcmp(mode, "auto") == 0;

    pthread_mutex_lock(&g_hw_mutex);
    int rc = acquire_triggered_scope(
        decimation,
        length,
        channels,
        source,
        (float)level_v,
        (float)pretrigger,
        timeout_ms,
        auto_mode,
        ch1,
        ch2,
        error,
        sizeof(error)
    );
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1);
        free(ch2);
        return write_text(fd, message);
    }

    rc = send_scope_frame(fd, ch1, ch2, length, channels);
    free(ch1);
    free(ch2);
    return rc;
}

static int start_stream(uint32_t decimation, uint32_t channels, uint32_t chunk_length, char *error, size_t error_size) {
    if (init_scope_mmap(error, error_size) != 0) return -1;

    scope_write(SCOPE_REG_DECIMATION, decimation);
    scope_write(SCOPE_REG_AVERAGE, 0u);
    scope_write(SCOPE_REG_TRIGGER_DELAY, DLV_SCOPE_LEN);
    scope_reset_state_machine();

    /*
     * PyRPL rolling mode: keep the trigger armed and trigger source off. The
     * write state machine keeps filling the 16k circular buffer.
     */
    scope_write(SCOPE_REG_TRIGGER_SOURCE, TRIG_OFF);
    scope_set_bit(SCOPE_REG_CTRL, CTRL_TRIGGER_ARMED_BIT, true);

    g_stream.running = 1;
    g_stream.decimation = decimation;
    g_stream.channels = channels;
    g_stream.chunk_length = chunk_length;
    g_stream.timing_valid = 0;
    update_stream_sample_counter(
        scope_read(SCOPE_REG_WRITE_PTR_CUR) % DLV_SCOPE_LEN
    );
    /* A stream restart creates a new sample-counter epoch. Active generators
     * remain usable as references, but their absolute start phase must be
     * treated as an unknown constant until they are retriggered. */
    g_asg[0].sample_origin_valid = 0;
    g_asg[1].sample_origin_valid = 0;

    LOG("START_STREAM direct decimation=%u channels=%u chunk_length=%u", decimation, channels, chunk_length);
    return 0;
}

static int stop_stream(char *error, size_t error_size) {
    (void)error;
    (void)error_size;
    if (g_scope != NULL) {
        scope_set_bit(SCOPE_REG_CTRL, CTRL_TRIGGER_ARMED_BIT, false);
        scope_write(SCOPE_REG_TRIGGER_SOURCE, TRIG_OFF);
    }
    g_stream.running = 0;
    g_stream.timing_valid = 0;
    LOG("STOP_STREAM");
    return 0;
}

static int read_stream(
    uint32_t chunk_length,
    uint32_t channels,
    float *ch1,
    float *ch2,
    uint64_t *end_sample_index,
    char *error,
    size_t error_size
) {
    if (init_scope_mmap(error, error_size) != 0) return -1;
    if (!g_stream.running) {
        snprintf(error, error_size, "stream is not running");
        return -1;
    }

    chunk_length = clamp_u32(chunk_length, 1u, DLV_SCOPE_MAX_LENGTH);
    uint32_t write_ptr = scope_read(SCOPE_REG_WRITE_PTR_CUR) % DLV_SCOPE_LEN;
    const uint64_t sample_index = update_stream_sample_counter(write_ptr);
    if (end_sample_index != NULL) *end_sample_index = sample_index;
    uint32_t first = (write_ptr + 1u + DLV_SCOPE_LEN - chunk_length) % DLV_SCOPE_LEN;

    for (uint32_t i = 0; i < chunk_length; ++i) {
        uint32_t src = (first + i) % DLV_SCOPE_LEN;
        if (channels & 0x1u) ch1[i] = scope_read_sample_v(SCOPE_BUF_CH1, src);
        if (channels & 0x2u) ch2[i] = scope_read_sample_v(SCOPE_BUF_CH2, src);
    }

    /* This path is called several times per second by the scope, FFT and
     * lock-in workers. Per-frame statistics and stderr flushing previously
     * consumed a material fraction of the ARM CPU and added timing jitter. */
    return 0;
}

static int handle_read_scope(int fd, const char *args) {
    uint32_t decimation = 64, length = DLV_SCOPE_LEN, channels = 3;
    char error[256];

    if (sscanf(args, "%u %u %u", &decimation, &length, &channels) != 3) {
        return write_text(fd, "ERR usage: READ_SCOPE decimation length channels\n");
    }
    decimation = clamp_u32(decimation, 1u, 65536u);
    length = clamp_u32(length, 1u, DLV_SCOPE_MAX_LENGTH);
    channels &= 0x3u;
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");

    float *ch1 = (float *)calloc(length, sizeof(float));
    float *ch2 = (float *)calloc(length, sizeof(float));
    if (!ch1 || !ch2) {
        free(ch1); free(ch2);
        return write_text(fd, "ERR out of memory\n");
    }

    pthread_mutex_lock(&g_hw_mutex);
    int rc = acquire_scope(decimation, length, channels, ch1, ch2, error, sizeof(error));
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1); free(ch2);
        return write_text(fd, message);
    }

    rc = send_scope_frame(fd, ch1, ch2, length, channels);
    free(ch1); free(ch2);
    return rc;
}

static int handle_start_stream(int fd, const char *args) {
    uint32_t decimation = 64, channels = 3, chunk_length = 2048;
    char error[256];

    if (sscanf(args, "%u %u %u", &decimation, &channels, &chunk_length) != 3) {
        return write_text(fd, "ERR usage: START_STREAM decimation channels chunk_length\n");
    }
    decimation = clamp_u32(decimation, 1u, 65536u);
    channels &= 0x3u;
    chunk_length = clamp_u32(chunk_length, 1u, DLV_SCOPE_MAX_LENGTH);
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");

    pthread_mutex_lock(&g_hw_mutex);
    int rc = start_stream(decimation, channels, chunk_length, error, sizeof(error));
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        return write_text(fd, message);
    }
    return write_text(fd, "OK START_STREAM\n");
}

static int handle_stop_stream(int fd) {
    char error[256];

    pthread_mutex_lock(&g_hw_mutex);
    int rc = stop_stream(error, sizeof(error));
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        return write_text(fd, message);
    }
    return write_text(fd, "OK STOP_STREAM\n");
}

/* Return only samples produced since this connection's previous request.
 * The cursor is per TCP client, while the FPGA stream itself remains shared.
 * If the client falls more than max_length samples behind, the returned end
 * index lets the PC report the exact unrecoverable count instead of silently
 * joining discontinuous data. */
static int handle_read_stream_next(
    int fd,
    const char *args,
    uint64_t *client_end_sample_index,
    bool *client_cursor_valid
) {
    uint32_t max_length = 2048u, channels = 3u;
    if (sscanf(args, "%u %u", &max_length, &channels) != 2) {
        return write_text(fd, "ERR usage: READ_STREAM_NEXT max_length channels\n");
    }
    max_length = clamp_u32(max_length, 1u, DLV_SCOPE_MAX_LENGTH);
    channels &= 0x3u;
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");

    float *ch1 = (float *)calloc(max_length, sizeof(float));
    float *ch2 = (float *)calloc(max_length, sizeof(float));
    if (!ch1 || !ch2) {
        free(ch1); free(ch2);
        return write_text(fd, "ERR out of memory\n");
    }

    pthread_mutex_lock(&g_hw_mutex);
    if (!g_stream.running || g_scope == NULL) {
        pthread_mutex_unlock(&g_hw_mutex);
        free(ch1); free(ch2);
        return write_text(fd, "ERR stream is not running\n");
    }

    const uint32_t write_ptr =
        scope_read(SCOPE_REG_WRITE_PTR_CUR) % DLV_SCOPE_LEN;
    const uint64_t end_sample_index = update_stream_sample_counter(write_ptr);
    uint64_t available = 0u;
    if (*client_cursor_valid && end_sample_index >= *client_end_sample_index) {
        available = end_sample_index - *client_end_sample_index;
    } else if (!*client_cursor_valid) {
        /* First request on an already-running connection: return the newest
         * bounded snapshot. START_STREAM initializes the cursor explicitly. */
        available = std::min(
            end_sample_index + 1u, (uint64_t)DLV_SCOPE_LEN
        );
    } else {
        /* A different client restarted the global stream epoch. */
        available = std::min(
            end_sample_index + 1u, (uint64_t)DLV_SCOPE_LEN
        );
    }

    const uint32_t length = (uint32_t)std::min(
        available, (uint64_t)max_length
    );
    const uint32_t first =
        (write_ptr + 1u + DLV_SCOPE_LEN - length) % DLV_SCOPE_LEN;
    for (uint32_t i = 0; i < length; ++i) {
        const uint32_t src = (first + i) % DLV_SCOPE_LEN;
        if (channels & 0x1u) ch1[i] = scope_read_sample_v(SCOPE_BUF_CH1, src);
        if (channels & 0x2u) ch2[i] = scope_read_sample_v(SCOPE_BUF_CH2, src);
    }
    *client_end_sample_index = end_sample_index;
    *client_cursor_valid = true;
    pthread_mutex_unlock(&g_hw_mutex);

    const int rc = send_stream_frame(
        fd, ch1, ch2, length, channels, end_sample_index
    );
    free(ch1); free(ch2);
    return rc;
}

static int handle_read_stream(int fd, const char *args, bool include_metadata) {
    uint32_t chunk_length = 2048, channels = 3;
    char error[256];

    if (sscanf(args, "%u %u", &chunk_length, &channels) != 2) {
        return write_text(fd, "ERR usage: READ_STREAM chunk_length channels\n");
    }
    chunk_length = clamp_u32(chunk_length, 1u, DLV_SCOPE_MAX_LENGTH);
    channels &= 0x3u;
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");

    float *ch1 = (float *)calloc(chunk_length, sizeof(float));
    float *ch2 = (float *)calloc(chunk_length, sizeof(float));
    if (!ch1 || !ch2) {
        free(ch1); free(ch2);
        return write_text(fd, "ERR out of memory\n");
    }

    uint64_t end_sample_index = 0u;
    pthread_mutex_lock(&g_hw_mutex);
    int rc = read_stream(
        chunk_length, channels, ch1, ch2, &end_sample_index, error, sizeof(error)
    );
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1); free(ch2);
        return write_text(fd, message);
    }

    if (include_metadata) {
        rc = send_stream_frame(
            fd, ch1, ch2, chunk_length, channels, end_sample_index
        );
    } else {
        /* Preserve the original DLV1 response for v0.2 and other legacy
         * clients.  New clients explicitly request READ_STREAM_META. */
        rc = send_scope_frame(fd, ch1, ch2, chunk_length, channels);
    }
    free(ch1); free(ch2);
    return rc;
}


static void fft_radix2(std::vector<std::complex<double>> &values) {
    const size_t n = values.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(values[i], values[j]);
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * M_PI / (double)len;
        const std::complex<double> wlen(cos(angle), sin(angle));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = values[i + j];
                const std::complex<double> v = values[i + j + len / 2] * w;
                values[i + j] = u + v;
                values[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

static void compute_live_fft(
    const float *samples,
    uint32_t length,
    const char *window,
    float *amplitude
) {
    std::vector<std::complex<double>> values(length);
    double mean = 0.0;
    for (uint32_t i = 0; i < length; ++i) mean += samples[i];
    mean /= (double)length;

    double coherent_gain_sum = 0.0;
    const bool use_hann = strcmp(window, "hann") == 0;
    for (uint32_t i = 0; i < length; ++i) {
        double weight = 1.0;
        if (use_hann && length > 1u) {
            weight = 0.5 - 0.5 * cos(
                2.0 * M_PI * (double)i / (double)(length - 1u)
            );
        }
        coherent_gain_sum += weight;
        values[i] = std::complex<double>(
            ((double)samples[i] - mean) * weight,
            0.0
        );
    }

    fft_radix2(values);
    const double scale = coherent_gain_sum > 0.0
        ? 2.0 / coherent_gain_sum
        : 2.0 / (double)length;
    const uint32_t bins = length / 2u + 1u;
    for (uint32_t i = 0; i < bins; ++i) {
        double value = std::abs(values[i]) * scale;
        if (i == 0u || (i == length / 2u && (length % 2u) == 0u)) {
            value *= 0.5;
        }
        amplitude[i] = (float)value;
    }
}

static int send_fft_frame(
    int fd,
    const float *amp1,
    const float *amp2,
    uint32_t bins,
    uint32_t channels,
    float df_hz
) {
    unsigned char header[16];
    memcpy(header, "DLF1", 4);
    memcpy(header + 4, &bins, sizeof(uint32_t));
    memcpy(header + 8, &channels, sizeof(uint32_t));
    memcpy(header + 12, &df_hz, sizeof(float));

    if (write_all(fd, header, sizeof(header)) < 0) return -1;
    if ((channels & 0x1u) &&
        write_all(fd, amp1, sizeof(float) * bins) < 0) return -1;
    if ((channels & 0x2u) &&
        write_all(fd, amp2, sizeof(float) * bins) < 0) return -1;
    return 0;
}

static int handle_read_fft(int fd, const char *args) {
    uint32_t length = DLV_SCOPE_LEN;
    uint32_t channels = 3u;
    char window[32] = "hann";
    char error[256];

    if (sscanf(args, "%u %u %31s", &length, &channels, window) != 3) {
        return write_text(fd, "ERR usage: READ_FFT length channels window\n");
    }

    channels &= 0x3u;
    if (channels == 0u) return write_text(fd, "ERR no channels selected\n");
    if (strcmp(window, "hann") != 0 && strcmp(window, "rectangular") != 0) {
        return write_text(fd, "ERR READ_FFT window must be hann or rectangular\n");
    }

    /* Radix-2 FFT and the native scope ring are both bounded at 16384. */
    if (length < 16u) length = 16u;
    if (length > DLV_SCOPE_LEN) length = DLV_SCOPE_LEN;
    uint32_t fft_length = 1u;
    while ((fft_length << 1u) <= length) fft_length <<= 1u;
    length = fft_length;

    float *ch1 = (float *)calloc(length, sizeof(float));
    float *ch2 = (float *)calloc(length, sizeof(float));
    const uint32_t bins = length / 2u + 1u;
    float *amp1 = (float *)calloc(bins, sizeof(float));
    float *amp2 = (float *)calloc(bins, sizeof(float));
    if (!ch1 || !ch2 || !amp1 || !amp2) {
        free(ch1); free(ch2); free(amp1); free(amp2);
        return write_text(fd, "ERR out of memory\n");
    }

    uint32_t decimation = 0u;
    pthread_mutex_lock(&g_hw_mutex);
    int rc = 0;
    if (!g_stream.running) {
        snprintf(error, sizeof(error), "READ_FFT requires active stream");
        rc = -1;
    } else {
        decimation = g_stream.decimation;
            rc = read_stream(
                length, channels, ch1, ch2, NULL, error, sizeof(error)
            );
        if (rc == 0) {
            if (channels & 0x1u) compute_live_fft(ch1, length, window, amp1);
            if (channels & 0x2u) compute_live_fft(ch2, length, window, amp2);
        }
    }
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1); free(ch2); free(amp1); free(amp2);
        return write_text(fd, message);
    }

    const float df_hz = (float)(
        (DLV_ADC_CLOCK_HZ / (double)decimation) / (double)length
    );
    rc = send_fft_frame(fd, amp1, amp2, bins, channels, df_hz);
    free(ch1); free(ch2); free(amp1); free(amp2);
    return rc;
}

static int send_lockin_frame(
    int fd,
    double x,
    double y,
    double magnitude,
    double phase_deg,
    double sample_rate_hz,
    double duration_s,
    double reference_frequency_hz,
    uint64_t end_sample_index,
    uint32_t timing_flags,
    bool extended_frame
) {
    if (!extended_frame) {
        unsigned char legacy_frame[4u + 6u * sizeof(double)];
        memcpy(legacy_frame, "DLI1", 4);
        memcpy(legacy_frame + 4, &x, sizeof(double));
        memcpy(legacy_frame + 12, &y, sizeof(double));
        memcpy(legacy_frame + 20, &magnitude, sizeof(double));
        memcpy(legacy_frame + 28, &phase_deg, sizeof(double));
        memcpy(legacy_frame + 36, &sample_rate_hz, sizeof(double));
        memcpy(legacy_frame + 44, &duration_s, sizeof(double));
        return write_all(fd, legacy_frame, sizeof(legacy_frame));
    }
    unsigned char frame[4u + 7u * sizeof(double) + sizeof(uint64_t) + sizeof(uint32_t)];
    memcpy(frame, "DLI2", 4);
    memcpy(frame + 4, &x, sizeof(double));
    memcpy(frame + 12, &y, sizeof(double));
    memcpy(frame + 20, &magnitude, sizeof(double));
    memcpy(frame + 28, &phase_deg, sizeof(double));
    memcpy(frame + 36, &sample_rate_hz, sizeof(double));
    memcpy(frame + 44, &duration_s, sizeof(double));
    memcpy(frame + 52, &reference_frequency_hz, sizeof(double));
    memcpy(frame + 60, &end_sample_index, sizeof(uint64_t));
    memcpy(frame + 68, &timing_flags, sizeof(uint32_t));
    return write_all(fd, frame, sizeof(frame));
}

static int handle_read_lockin(int fd, const char *args) {
    uint32_t input_channel = 1u;
    double frequency_hz = 1000.0;
    double bandwidth_hz = 100.0;
    double reference_phase_deg = 0.0;
    double gain = 1.0;
    char reference_source[32] = "internal";
    double integration_cycles = 10.0;
    char error[256];

    const int parsed = sscanf(
            args,
            "%u %lf %lf %lf %lf %31s %lf",
            &input_channel,
            &frequency_hz,
            &bandwidth_hz,
            &reference_phase_deg,
            &gain,
            reference_source,
            &integration_cycles
        );
    if (parsed < 5) {
        return write_text(
            fd,
            "ERR usage: READ_LOCKIN input frequency_hz bandwidth_hz phase_deg gain [internal|out1|out2] [cycles]\n"
        );
    }
    if (input_channel != 1u && input_channel != 2u) {
        return write_text(fd, "ERR lock-in input must be 1 or 2\n");
    }
    if (!std::isfinite(frequency_hz) || frequency_hz <= 0.0 ||
        !std::isfinite(bandwidth_hz) || bandwidth_hz <= 0.0 ||
        !std::isfinite(reference_phase_deg) || !std::isfinite(gain) ||
        !std::isfinite(integration_cycles) || integration_cycles < 1.0 ||
        integration_cycles > 10000.0) {
        return write_text(fd, "ERR invalid lock-in settings\n");
    }

    pthread_mutex_lock(&g_hw_mutex);
    if (!g_stream.running) {
        pthread_mutex_unlock(&g_hw_mutex);
        return write_text(fd, "ERR READ_LOCKIN requires active stream\n");
    }

    const double sample_rate_hz = DLV_ADC_CLOCK_HZ / (double)g_stream.decimation;
    double reference_frequency_hz = frequency_hz;
    double phase_origin_deg = reference_phase_deg;
    uint64_t reference_origin_sample = 0u;
    uint32_t timing_flags = 0x1u; /* FPGA scope sample-counter timebase. */
    int asg_index = -1;
    if (strcmp(reference_source, "internal") == 0) {
        asg_index = -1;
    } else if (strcmp(reference_source, "out1") == 0) {
        asg_index = 0;
    } else if (strcmp(reference_source, "out2") == 0) {
        asg_index = 1;
    } else {
        pthread_mutex_unlock(&g_hw_mutex);
        return write_text(fd, "ERR lock-in reference must be internal, out1, or out2\n");
    }
    if (asg_index >= 0) {
        if (!g_asg[asg_index].running) {
            pthread_mutex_unlock(&g_hw_mutex);
            return write_text(fd, "ERR selected lock-in ASG reference is not running\n");
        }
        reference_frequency_hz = g_asg[asg_index].frequency_hz;
        phase_origin_deg += g_asg[asg_index].phase_deg;
        if (g_asg[asg_index].sample_origin_valid) {
            reference_origin_sample = g_asg[asg_index].start_sample;
            timing_flags |= 0x2u; /* Referenced to an active ASG channel. */
        }
    }

    if (reference_frequency_hz >= sample_rate_hz * 0.5) {
        pthread_mutex_unlock(&g_hw_mutex);
        return write_text(fd, "ERR lock-in frequency must be below Nyquist\n");
    }

    const double coherent_cycles = ceil(std::max(
        integration_cycles,
        reference_frequency_hz / bandwidth_hz
    ));
    const double integration_s = coherent_cycles / reference_frequency_hz;
    uint32_t length = (uint32_t)llround(integration_s * sample_rate_hz);
    length = clamp_u32(length, 256u, DLV_SCOPE_LEN);
    float *ch1 = (float *)calloc(length, sizeof(float));
    float *ch2 = (float *)calloc(length, sizeof(float));
    if (!ch1 || !ch2) {
        free(ch1);
        free(ch2);
        pthread_mutex_unlock(&g_hw_mutex);
        return write_text(fd, "ERR out of memory\n");
    }

    const uint32_t channels = input_channel == 1u ? 1u : 2u;
    uint64_t end_sample_index = 0u;
    int rc = read_stream(
        length, channels, ch1, ch2, &end_sample_index, error, sizeof(error)
    );

    pthread_mutex_unlock(&g_hw_mutex);
    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1);
        free(ch2);
        return write_text(fd, message);
    }
    if (end_sample_index + 1u < (uint64_t)length) {
        free(ch1);
        free(ch2);
        return write_text(fd, "ERR lock-in warming up FPGA acquisition buffer\n");
    }

    const float *samples = input_channel == 1u ? ch1 : ch2;
    double mean = 0.0;
    for (uint32_t i = 0; i < length; ++i) mean += (double)samples[i];
    mean /= (double)length;

    const double phase_step =
        2.0 * M_PI * reference_frequency_hz / sample_rate_hz;
    const uint64_t relative_end_sample =
        end_sample_index >= reference_origin_sample
            ? end_sample_index - reference_origin_sample
            : end_sample_index;
    const double end_phase = fmod(
        phase_step * (double)relative_end_sample +
            phase_origin_deg * M_PI / 180.0,
        2.0 * M_PI
    );
    double x = 0.0;
    double y = 0.0;
    const double first_angle =
        end_phase - phase_step * (double)(length - 1u);
    double reference_cos = cos(first_angle);
    double reference_sin = sin(first_angle);
    const double step_cos = cos(phase_step);
    const double step_sin = sin(phase_step);
    for (uint32_t i = 0; i < length; ++i) {
        const double value = (double)samples[i] - mean;
        x += value * reference_cos;
        y -= value * reference_sin;
        const double next_cos =
            reference_cos * step_cos - reference_sin * step_sin;
        reference_sin =
            reference_sin * step_cos + reference_cos * step_sin;
        reference_cos = next_cos;
        if ((i & 0x3FFu) == 0x3FFu) {
            const double norm = hypot(reference_cos, reference_sin);
            if (norm > 0.0) {
                reference_cos /= norm;
                reference_sin /= norm;
            }
        }
    }
    x *= 2.0 * gain / (double)length;
    y *= 2.0 * gain / (double)length;
    const double magnitude = hypot(x, y);
    const double measured_phase_deg = atan2(y, x) * 180.0 / M_PI;
    const double duration_s = (double)length / sample_rate_hz;
    free(ch1);
    free(ch2);

    return send_lockin_frame(
        fd,
        x,
        y,
        magnitude,
        measured_phase_deg,
        sample_rate_hz,
        duration_s,
        reference_frequency_hz,
        end_sample_index,
        timing_flags,
        parsed >= 6
    );
}

static int output_to_channel(const char *output, rp_channel_t *channel) {
    if (strcmp(output, "out1") == 0 || strcmp(output, "OUT1") == 0 || strcmp(output, "asg0") == 0) {
        *channel = RP_CH_1;
        return 0;
    }
    if (strcmp(output, "out2") == 0 || strcmp(output, "OUT2") == 0 || strcmp(output, "asg1") == 0) {
        *channel = RP_CH_2;
        return 0;
    }
    return -1;
}

static int waveform_to_rp(const char *waveform, rp_waveform_t *rp_waveform) {
    if (strcmp(waveform, "sin") == 0 || strcmp(waveform, "sine") == 0 || strcmp(waveform, "cos") == 0 || strcmp(waveform, "cosine") == 0) {
        *rp_waveform = RP_WAVEFORM_SINE;
        return 0;
    }
    if (strcmp(waveform, "square") == 0) {
        *rp_waveform = RP_WAVEFORM_SQUARE;
        return 0;
    }
    if (strcmp(waveform, "dc") == 0) {
        *rp_waveform = RP_WAVEFORM_DC;
        return 0;
    }
    return -1;
}

static int handle_set_asg(int fd, const char *args) {
    char output[32] = "out1";
    char waveform[32] = "sin";
    double frequency_hz = 1000.0, amplitude_v = 0.1, offset_v = 0.0, phase_deg = 0.0;
    if (sscanf(args, "%31s %31s %lf %lf %lf %lf", output, waveform, &frequency_hz, &amplitude_v, &offset_v, &phase_deg) < 5) {
        return write_text(fd, "ERR usage: SET_ASG output waveform frequency_hz amplitude_v offset_v [phase_deg]\n");
    }

    rp_channel_t channel;
    rp_waveform_t rp_waveform;
    if (output_to_channel(output, &channel) != 0) return write_text(fd, "ERR invalid output\n");
    if (waveform_to_rp(waveform, &rp_waveform) != 0) return write_text(fd, "ERR unsupported waveform\n");

    if (amplitude_v < 0.0) amplitude_v = -amplitude_v;
    if (amplitude_v > 1.0) amplitude_v = 1.0;
    if (offset_v > 1.0) offset_v = 1.0;
    if (offset_v < -1.0) offset_v = -1.0;
    if (frequency_hz < 0.001) frequency_hz = 0.001;

    pthread_mutex_lock(&g_hw_mutex);
    int ok = 1;

    /* Configure the generator from a clean state.  Without resetting and
     * explicitly triggering the channel, some Red Pitaya firmware versions
     * accept the settings but keep the output state machine idle or stale.
     */
    ok &= (rp_GenOutDisable(channel) == RP_OK);
    ok &= (rp_GenResetChannelSM(channel) == RP_OK);
    ok &= (rp_GenResetTrigger(channel) == RP_OK);
    ok &= (rp_GenWaveform(channel, rp_waveform) == RP_OK);
    ok &= (rp_GenFreq(channel, (float)frequency_hz) == RP_OK);
    ok &= (rp_GenAmp(channel, (float)amplitude_v) == RP_OK);
    ok &= (rp_GenOffset(channel, (float)offset_v) == RP_OK);
    ok &= (rp_GenPhase(channel, (float)phase_deg) == RP_OK);
    ok &= (rp_GenTriggerSource(channel, RP_GEN_TRIG_SRC_INTERNAL) == RP_OK);
    ok &= (rp_GenOutEnable(channel) == RP_OK);
    ok &= (rp_GenTriggerOnly(channel) == RP_OK);

    float actual_frequency_hz = (float)frequency_hz;
    ok &= (rp_GenGetFreq(channel, &actual_frequency_hz) == RP_OK);
    const int asg_index = channel == RP_CH_1 ? 0 : 1;
    g_asg[asg_index].running = ok ? 1 : 0;
    g_asg[asg_index].frequency_hz = (double)actual_frequency_hz;
    g_asg[asg_index].phase_deg = phase_deg;
    g_asg[asg_index].sample_origin_valid = 0;
    if (ok && g_stream.running && g_scope != NULL) {
        g_asg[asg_index].start_sample = update_stream_sample_counter(
            scope_read(SCOPE_REG_WRITE_PTR_CUR) % DLV_SCOPE_LEN
        );
        g_asg[asg_index].sample_origin_valid = 1;
    }
    pthread_mutex_unlock(&g_hw_mutex);

    if (!ok) return write_text(fd, "ERR generator configuration failed\n");
    LOG("SET_ASG output=%s waveform=%s requested_freq=%g actual_freq=%g amp=%g offset=%g phase=%g", output, waveform, frequency_hz, (double)actual_frequency_hz, amplitude_v, offset_v, phase_deg);
    return write_text(fd, "OK SET_ASG\n");
}

static int handle_stop_asg(int fd, const char *args) {
    char output[32] = "out1";
    sscanf(args, "%31s", output);
    rp_channel_t channel;
    if (output_to_channel(output, &channel) != 0) return write_text(fd, "ERR invalid output\n");

    pthread_mutex_lock(&g_hw_mutex);
    rp_GenAmp(channel, 0.0f);
    rp_GenOutDisable(channel);
    g_asg[channel == RP_CH_1 ? 0 : 1].running = 0;
    pthread_mutex_unlock(&g_hw_mutex);

    LOG("STOP_ASG output=%s", output);
    return write_text(fd, "OK STOP_ASG\n");
}

static int safe_shutdown_hardware(void) {
    int ok = 1;
    pthread_mutex_lock(&g_hw_mutex);
    if (g_scope != NULL) {
        scope_set_bit(SCOPE_REG_CTRL, CTRL_TRIGGER_ARMED_BIT, false);
        scope_write(SCOPE_REG_TRIGGER_SOURCE, TRIG_OFF);
    }
    g_stream.running = 0;
    g_stream.timing_valid = 0;

    ok &= (rp_GenAmp(RP_CH_1, 0.0f) == RP_OK);
    ok &= (rp_GenAmp(RP_CH_2, 0.0f) == RP_OK);
    ok &= (rp_GenOutDisable(RP_CH_1) == RP_OK);
    ok &= (rp_GenOutDisable(RP_CH_2) == RP_OK);
    g_asg[0].running = 0;
    g_asg[1].running = 0;

    ok &= (rp_DpinSetDirection(RP_DIO1_P, RP_OUT) == RP_OK);
    ok &= (rp_DpinSetState(RP_DIO1_P, RP_LOW) == RP_OK);
    pthread_mutex_unlock(&g_hw_mutex);
    LOG("SAFE_SHUTDOWN stream=stopped out1=off out2=off DIO1_P=low");
    return ok ? 0 : -1;
}

static int handle_safe_shutdown(int fd) {
    if (safe_shutdown_hardware() != 0) {
        return write_text(fd, "ERR safe shutdown hardware command failed\n");
    }
    return write_text(fd, "OK SAFE_SHUTDOWN\n");
}

static int parse_dio_pin(const char *name, rp_dpin_t *pin) {
    if (pin == NULL || name == NULL) return -1;
    if (strcmp(name, "DIO0_P") == 0) { *pin = RP_DIO0_P; return 0; }
    if (strcmp(name, "DIO1_P") == 0) { *pin = RP_DIO1_P; return 0; }
    if (strcmp(name, "DIO2_P") == 0) { *pin = RP_DIO2_P; return 0; }
    if (strcmp(name, "DIO3_P") == 0) { *pin = RP_DIO3_P; return 0; }
    if (strcmp(name, "DIO4_P") == 0) { *pin = RP_DIO4_P; return 0; }
    if (strcmp(name, "DIO5_P") == 0) { *pin = RP_DIO5_P; return 0; }
    if (strcmp(name, "DIO6_P") == 0) { *pin = RP_DIO6_P; return 0; }
    if (strcmp(name, "DIO7_P") == 0) { *pin = RP_DIO7_P; return 0; }
    if (strcmp(name, "DIO0_N") == 0) { *pin = RP_DIO0_N; return 0; }
    if (strcmp(name, "DIO1_N") == 0) { *pin = RP_DIO1_N; return 0; }
    if (strcmp(name, "DIO2_N") == 0) { *pin = RP_DIO2_N; return 0; }
    if (strcmp(name, "DIO3_N") == 0) { *pin = RP_DIO3_N; return 0; }
    if (strcmp(name, "DIO4_N") == 0) { *pin = RP_DIO4_N; return 0; }
    if (strcmp(name, "DIO5_N") == 0) { *pin = RP_DIO5_N; return 0; }
    if (strcmp(name, "DIO6_N") == 0) { *pin = RP_DIO6_N; return 0; }
    if (strcmp(name, "DIO7_N") == 0) { *pin = RP_DIO7_N; return 0; }
    return -1;
}

static int handle_set_dio(int fd, const char *args) {
    char pin_name[32];
    unsigned int state = 0;
    rp_dpin_t pin;

    if (sscanf(args, "%31s %u", pin_name, &state) != 2) {
        return write_text(fd, "ERR usage: SET_DIO pin state\n");
    }
    if (parse_dio_pin(pin_name, &pin) != 0) {
        return write_text(fd, "ERR unknown DIO pin\n");
    }

    pthread_mutex_lock(&g_hw_mutex);
    int rc_dir = rp_DpinSetDirection(pin, RP_OUT);
    int rc_state = rp_DpinSetState(pin, state ? RP_HIGH : RP_LOW);
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc_dir != RP_OK || rc_state != RP_OK) {
        char message[128];
        snprintf(message, sizeof(message), "ERR SET_DIO failed direction=%d state=%d\n", rc_dir, rc_state);
        return write_text(fd, message);
    }

    LOG("SET_DIO %s %u", pin_name, state ? 1u : 0u);
    return write_text(fd, state ? "OK SET_DIO 1\n" : "OK SET_DIO 0\n");
}

static int handle_get_dio(int fd, const char *args) {
    char pin_name[32];
    rp_dpin_t pin;
    rp_pinState_t state = RP_LOW;

    if (sscanf(args, "%31s", pin_name) != 1) {
        return write_text(fd, "ERR usage: GET_DIO pin\n");
    }
    if (parse_dio_pin(pin_name, &pin) != 0) {
        return write_text(fd, "ERR unknown DIO pin\n");
    }

    pthread_mutex_lock(&g_hw_mutex);
    int rc = rp_DpinGetState(pin, &state);
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != RP_OK) {
        char message[128];
        snprintf(message, sizeof(message), "ERR GET_DIO failed state=%d\n", rc);
        return write_text(fd, message);
    }

    char message[64];
    snprintf(message, sizeof(message), "DIO %s %u\n", pin_name, state == RP_HIGH ? 1u : 0u);
    return write_text(fd, message);
}


static int parse_ain_channel(const char *name, unsigned int *channel) {
    if (name == NULL || channel == NULL) return -1;
    if (strcmp(name, "0") == 0 || strcmp(name, "AIN0") == 0) { *channel = 0u; return 0; }
    if (strcmp(name, "1") == 0 || strcmp(name, "AIN1") == 0) { *channel = 1u; return 0; }
    if (strcmp(name, "2") == 0 || strcmp(name, "AIN2") == 0) { *channel = 2u; return 0; }
    if (strcmp(name, "3") == 0 || strcmp(name, "AIN3") == 0) { *channel = 3u; return 0; }
    return -1;
}

static int handle_get_ain(int fd, const char *args) {
    char channel_name[32];
    unsigned int channel = 0;
    float value = 0.0f;

    if (sscanf(args, "%31s", channel_name) != 1) {
        return write_text(fd, "ERR usage: GET_AIN channel\n");
    }
    if (parse_ain_channel(channel_name, &channel) != 0) {
        return write_text(fd, "ERR unknown AIN channel\n");
    }

    uint32_t raw = 0;

    pthread_mutex_lock(&g_hw_mutex);
    int rc = rp_AIpinGetValue(channel, &value, &raw);
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != RP_OK) {
        char message[128];
        snprintf(message, sizeof(message), "ERR GET_AIN failed channel=%u rc=%d\n", channel, rc);
        return write_text(fd, message);
    }

    char message[128];
    snprintf(message, sizeof(message), "AIN%u %.9g raw=%u\n", channel, (double)value, raw);
    return write_text(fd, message);
}

static int handle_get_ain_stats(int fd, const char *args) {
    char channel_name[32];
    unsigned int channel = 0;
    uint32_t samples = 64u;
    uint32_t interval_us = 312u;

    if (sscanf(args, "%31s %u %u", channel_name, &samples, &interval_us) < 1) {
        return write_text(fd, "ERR usage: GET_AIN_STATS channel [samples] [interval_us]\n");
    }
    if (parse_ain_channel(channel_name, &channel) != 0) {
        return write_text(fd, "ERR unknown AIN channel\n");
    }
    samples = clamp_u32(samples, 1u, 256u);
    interval_us = clamp_u32(interval_us, 0u, 10000u);

    double sum = 0.0;
    float minimum = INFINITY;
    float maximum = -INFINITY;
    for (uint32_t i = 0; i < samples; ++i) {
        float value = 0.0f;
        uint32_t raw = 0u;
        pthread_mutex_lock(&g_hw_mutex);
        int rc = rp_AIpinGetValue(channel, &value, &raw);
        pthread_mutex_unlock(&g_hw_mutex);
        if (rc != RP_OK) {
            char message[128];
            snprintf(message, sizeof(message), "ERR GET_AIN_STATS failed channel=%u rc=%d\n", channel, rc);
            return write_text(fd, message);
        }
        sum += (double)value;
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        if (i + 1u < samples && interval_us > 0u) usleep(interval_us);
    }

    char message[192];
    snprintf(
        message,
        sizeof(message),
        "AIN_STATS %u %.9g %.9g %.9g samples=%u interval_us=%u\n",
        channel,
        sum / (double)samples,
        (double)minimum,
        (double)maximum,
        samples,
        interval_us
    );
    return write_text(fd, message);
}

static int handle_status(int fd) {
    char message[256];
    snprintf(
        message,
        sizeof(message),
        "STATUS stream=%s decimation=%u channels=%u chunk_length=%u scope_engine=direct_fpga\n",
        g_stream.running ? "running" : "stopped",
        g_stream.decimation,
        g_stream.channels,
        g_stream.chunk_length
    );
    return write_text(fd, message);
}

struct client_context {
    int fd;
};

static void handle_client(int client_fd) {
    char line[DLV_MAX_LINE];
    uint64_t next_stream_end_sample_index = 0u;
    bool next_stream_cursor_valid = false;

    LOG("Client connected");
    while (g_running) {
        int n = read_line(client_fd, line, sizeof(line));
        if (n <= 0) break;

        if (strcmp(line, "PING") == 0) {
            if (write_text(client_fd, "PONG\n") < 0) break;
        } else if (strcmp(line, "IDN") == 0) {
            if (write_text(client_fd, "DIAMONDLEV_SERVER direct_fpga_scope\n") < 0) break;
        } else if (strcmp(line, "VERSION") == 0) {
            if (write_text(client_fd, "DIAMONDLEV_SERVER_VERSION " DLV_SERVER_VERSION "\n") < 0) break;
        } else if (strcmp(line, "CAPABILITIES") == 0) {
            if (write_text(client_fd, "CAPABILITIES READ_STREAM_META READ_STREAM_NEXT READ_LOCKIN GET_AIN_STATS SAFE_SHUTDOWN\n") < 0) break;
        } else if (strcmp(line, "STATUS") == 0) {
            if (handle_status(client_fd) < 0) break;
        } else if (strncmp(line, "READ_TRIGGERED_SCOPE ", 21) == 0) {
            if (handle_read_triggered_scope(client_fd, line + 21) < 0) break;
        } else if (strncmp(line, "READ_SCOPE ", 11) == 0) {
            if (handle_read_scope(client_fd, line + 11) < 0) break;
        } else if (strncmp(line, "START_STREAM ", 13) == 0) {
            if (handle_start_stream(client_fd, line + 13) < 0) break;
            /* START_STREAM sets sample counter zero at the current completed
             * sample. The first NEXT response should begin with samples that
             * arrive after it, rather than one stale pre-start sample. */
            next_stream_end_sample_index = 0u;
            next_stream_cursor_valid = true;
        } else if (strcmp(line, "STOP_STREAM") == 0) {
            if (handle_stop_stream(client_fd) < 0) break;
        } else if (strncmp(line, "READ_STREAM_META ", 17) == 0) {
            if (handle_read_stream(client_fd, line + 17, true) < 0) break;
        } else if (strncmp(line, "READ_STREAM_NEXT ", 17) == 0) {
            if (handle_read_stream_next(
                client_fd,
                line + 17,
                &next_stream_end_sample_index,
                &next_stream_cursor_valid
            ) < 0) break;
        } else if (strncmp(line, "READ_STREAM ", 12) == 0) {
            if (handle_read_stream(client_fd, line + 12, false) < 0) break;
        } else if (strncmp(line, "READ_FFT ", 9) == 0) {
            if (handle_read_fft(client_fd, line + 9) < 0) break;
        } else if (strncmp(line, "READ_LOCKIN ", 12) == 0) {
            if (handle_read_lockin(client_fd, line + 12) < 0) break;
        } else if (strncmp(line, "SET_DIO ", 8) == 0) {
            if (handle_set_dio(client_fd, line + 8) < 0) break;
        } else if (strncmp(line, "GET_DIO ", 8) == 0) {
            if (handle_get_dio(client_fd, line + 8) < 0) break;
        } else if (strncmp(line, "GET_AIN_STATS ", 14) == 0) {
            if (handle_get_ain_stats(client_fd, line + 14) < 0) break;
        } else if (strncmp(line, "GET_AIN ", 8) == 0) {
            if (handle_get_ain(client_fd, line + 8) < 0) break;
        } else if (strncmp(line, "SET_ASG ", 8) == 0) {
            if (handle_set_asg(client_fd, line + 8) < 0) break;
        } else if (strncmp(line, "STOP_ASG", 8) == 0) {
            const char *args = line + 8;
            while (*args == ' ') args++;
            if (handle_stop_asg(client_fd, args) < 0) break;
        } else if (strcmp(line, "SAFE_SHUTDOWN") == 0) {
            if (handle_safe_shutdown(client_fd) < 0) break;
        } else {
            LOG("Unknown command: %s", line);
            if (write_text(client_fd, "ERR UNKNOWN_COMMAND\n") < 0) break;
        }
    }
    LOG("Client disconnected");
}

static void *client_thread_main(void *arg) {
    struct client_context *ctx = (struct client_context *)arg;
    if (ctx == NULL) return NULL;
    int client_fd = ctx->fd;
    free(ctx);
    handle_client(client_fd);
    close(client_fd);
    return NULL;
}

int main(int argc, char **argv) {
    int port = DLV_DEFAULT_PORT;
    if (argc > 1) {
        port = atoi(argv[1]);
        if (port <= 0 || port > 65535) {
            fprintf(stderr, "Invalid port: %s\n", argv[1]);
            return 2;
        }
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    /*
     * Boot-safe startup:
     * reserve TCP port 2222 before initializing FPGA hardware.
     * Avoid broad rp_GenReset() during service startup.
     */
    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("socket");
        return 1;
    }
    g_server_fd = server_fd;

    int yes = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons((uint16_t)port);

    if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
        perror("bind");
        close(server_fd);
        g_server_fd = -1;
        return 1;
    }
    if (listen(server_fd, 8) < 0) {
        perror("listen");
        close(server_fd);
        g_server_fd = -1;
        return 1;
    }

    if (rp_Init() != RP_OK) {
        fprintf(stderr, "rp_Init failed\n");
        close(server_fd);
        g_server_fd = -1;
        return 1;
    }

    /* Explicit startup safety without resetting the whole generator subsystem. */
    rp_GenOutDisable(RP_CH_1);
    rp_GenOutDisable(RP_CH_2);
    rp_DpinSetDirection(RP_DIO1_P, RP_OUT);
    rp_DpinSetState(RP_DIO1_P, RP_LOW);

    char error[256];
    if (init_scope_mmap(error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        close(server_fd);
        g_server_fd = -1;
        rp_Release();
        return 1;
    }

    LOG("DIAMONDLEV_SERVER direct-fpga listening on port %d", port);
    while (g_running) {
        int client_fd = accept(server_fd, NULL, NULL);
        if (client_fd < 0) {
            if (errno == EINTR && g_running) continue;
            if (g_running) perror("accept");
            break;
        }
        configure_client_socket(client_fd);

        struct client_context *ctx = (struct client_context *)calloc(1, sizeof(struct client_context));
        if (ctx == NULL) {
            close(client_fd);
            continue;
        }
        ctx->fd = client_fd;

        pthread_t thread;
        int rc = pthread_create(&thread, NULL, client_thread_main, ctx);
        if (rc != 0) {
            close(client_fd);
            free(ctx);
            continue;
        }
        pthread_detach(thread);
    }

    safe_shutdown_hardware();
    close(server_fd);
    release_scope_mmap();
    rp_Release();
    return 0;
}
