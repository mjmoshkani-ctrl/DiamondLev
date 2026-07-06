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
 *   START_STREAM decimation channels chunk_length
 *   STOP_STREAM
 *   READ_STREAM chunk_length channels
 *   SET_ASG output waveform frequency_hz amplitude_v offset_v phase_deg
 *   STOP_ASG output
 *
 * Binary frame:
 *   magic      4 bytes   "DLV1"
 *   length     uint32    samples per enabled channel, little endian
 *   channels   uint32    channel bitmask, bit0=IN1, bit1=IN2
 *   payload    float32   channel-major samples: IN1, then IN2
 */

#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <rp.h>

#define DLV_DEFAULT_PORT 2222
#define DLV_MAX_LINE 256
#define DLV_SCOPE_LEN 16384u
#define DLV_SCOPE_MAX_LENGTH 16384u
#define DLV_ADC_CLOCK_HZ 125000000.0
#define DLV_MAGIC "DLV1"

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
} stream_state_t;

static stream_state_t g_stream = {0, 64, 3, 2048};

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
        ssize_t written = send(fd, ptr, length, 0);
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
    LOG("STOP_STREAM");
    return 0;
}

static int read_stream(uint32_t chunk_length, uint32_t channels, float *ch1, float *ch2, char *error, size_t error_size) {
    if (init_scope_mmap(error, error_size) != 0) return -1;
    if (!g_stream.running) {
        snprintf(error, error_size, "stream is not running");
        return -1;
    }

    chunk_length = clamp_u32(chunk_length, 1u, DLV_SCOPE_MAX_LENGTH);
    uint32_t write_ptr = scope_read(SCOPE_REG_WRITE_PTR_CUR) % DLV_SCOPE_LEN;
    uint32_t first = (write_ptr + 1u + DLV_SCOPE_LEN - chunk_length) % DLV_SCOPE_LEN;

    for (uint32_t i = 0; i < chunk_length; ++i) {
        uint32_t src = (first + i) % DLV_SCOPE_LEN;
        if (channels & 0x1u) ch1[i] = scope_read_sample_v(SCOPE_BUF_CH1, src);
        if (channels & 0x2u) ch2[i] = scope_read_sample_v(SCOPE_BUF_CH2, src);
    }

    LOG("READ_STREAM direct write_ptr=%u first=%u chunk_length=%u channels=%u", write_ptr, first, chunk_length, channels);
    if (channels & 0x1u) log_channel_stats("READ_STREAM IN1", ch1, chunk_length);
    if (channels & 0x2u) log_channel_stats("READ_STREAM IN2", ch2, chunk_length);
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

static int handle_read_stream(int fd, const char *args) {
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

    pthread_mutex_lock(&g_hw_mutex);
    int rc = read_stream(chunk_length, channels, ch1, ch2, error, sizeof(error));
    pthread_mutex_unlock(&g_hw_mutex);

    if (rc != 0) {
        char message[320];
        snprintf(message, sizeof(message), "ERR %s\n", error);
        free(ch1); free(ch2);
        return write_text(fd, message);
    }

    rc = send_scope_frame(fd, ch1, ch2, chunk_length, channels);
    free(ch1); free(ch2);
    return rc;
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
    (void)phase_deg;
    ok &= (rp_GenTriggerSource(channel, RP_GEN_TRIG_SRC_INTERNAL) == RP_OK);
    ok &= (rp_GenOutEnable(channel) == RP_OK);
    ok &= (rp_GenTriggerOnly(channel) == RP_OK);
    pthread_mutex_unlock(&g_hw_mutex);

    if (!ok) return write_text(fd, "ERR generator configuration failed\n");
    LOG("SET_ASG output=%s waveform=%s freq=%g amp=%g offset=%g phase=%g", output, waveform, frequency_hz, amplitude_v, offset_v, phase_deg);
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
    pthread_mutex_unlock(&g_hw_mutex);

    LOG("STOP_ASG output=%s", output);
    return write_text(fd, "OK STOP_ASG\n");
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

    LOG("Client connected");
    while (g_running) {
        int n = read_line(client_fd, line, sizeof(line));
        if (n <= 0) break;

        if (strcmp(line, "PING") == 0) {
            if (write_text(client_fd, "PONG\n") < 0) break;
        } else if (strcmp(line, "IDN") == 0) {
            if (write_text(client_fd, "DIAMONDLEV_SERVER direct_fpga_scope\n") < 0) break;
        } else if (strcmp(line, "STATUS") == 0) {
            if (handle_status(client_fd) < 0) break;
        } else if (strncmp(line, "READ_SCOPE ", 11) == 0) {
            if (handle_read_scope(client_fd, line + 11) < 0) break;
        } else if (strncmp(line, "START_STREAM ", 13) == 0) {
            if (handle_start_stream(client_fd, line + 13) < 0) break;
        } else if (strcmp(line, "STOP_STREAM") == 0) {
            if (handle_stop_stream(client_fd) < 0) break;
        } else if (strncmp(line, "READ_STREAM ", 12) == 0) {
            if (handle_read_stream(client_fd, line + 12) < 0) break;
        } else if (strncmp(line, "SET_ASG ", 8) == 0) {
            if (handle_set_asg(client_fd, line + 8) < 0) break;
        } else if (strncmp(line, "STOP_ASG", 8) == 0) {
            const char *args = line + 8;
            while (*args == ' ') args++;
            if (handle_stop_asg(client_fd, args) < 0) break;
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

    if (rp_Init() != RP_OK) {
        fprintf(stderr, "rp_Init failed\n");
        return 1;
    }

    /* Put both generator outputs in a known safe state at server startup. */
    rp_GenReset();
    rp_GenOutDisable(RP_CH_1);
    rp_GenOutDisable(RP_CH_2);

    char error[256];
    if (init_scope_mmap(error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        rp_Release();
        return 1;
    }

    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("socket");
        release_scope_mmap();
        rp_Release();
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
        release_scope_mmap();
        rp_Release();
        return 1;
    }
    if (listen(server_fd, 8) < 0) {
        perror("listen");
        close(server_fd);
        release_scope_mmap();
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

    close(server_fd);
    release_scope_mmap();
    rp_Release();
    return 0;
}
