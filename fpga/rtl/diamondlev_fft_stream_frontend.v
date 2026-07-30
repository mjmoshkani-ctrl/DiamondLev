`timescale 1ns / 1ps

// Selects one ADC input, applies a Q1.15 window coefficient, and frames a
// fixed-length real stream for a Xilinx FFT AXI-Stream IP block.
module diamondlev_fft_stream_frontend #(
    parameter integer ADC_WIDTH = 14,
    parameter integer FFT_LENGTH = 16384
) (
    input  wire                         clk,
    input  wire                         reset_n,
    input  wire                         frame_start,
    input  wire                         input_select,
    input  wire                         adc_valid,
    input  wire signed [ADC_WIDTH-1:0]  adc_in1,
    input  wire signed [ADC_WIDTH-1:0]  adc_in2,

    output wire [$clog2(FFT_LENGTH)-1:0] window_address,
    input  wire signed [15:0]            window_coefficient,

    output reg  [31:0]                  fft_s_axis_tdata,
    output reg                          fft_s_axis_tvalid,
    output reg                          fft_s_axis_tlast,
    input  wire                         fft_s_axis_tready,
    output reg                          overflow
);

    localparam integer ADDRESS_WIDTH = $clog2(FFT_LENGTH);
    reg active;
    reg [ADDRESS_WIDTH-1:0] sample_index;
    wire signed [ADC_WIDTH-1:0] selected_adc =
        input_select ? adc_in2 : adc_in1;
    wire signed [ADC_WIDTH+15:0] window_product =
        selected_adc * window_coefficient;
    wire signed [15:0] windowed_sample = window_product >>> 15;

    assign window_address = sample_index;

    always @(posedge clk) begin
        if (!reset_n) begin
            active <= 1'b0;
            sample_index <= {ADDRESS_WIDTH{1'b0}};
            fft_s_axis_tdata <= 32'd0;
            fft_s_axis_tvalid <= 1'b0;
            fft_s_axis_tlast <= 1'b0;
            overflow <= 1'b0;
        end else begin
            fft_s_axis_tvalid <= 1'b0;
            fft_s_axis_tlast <= 1'b0;
            if (frame_start) begin
                active <= 1'b1;
                sample_index <= {ADDRESS_WIDTH{1'b0}};
                overflow <= 1'b0;
            end

            if (active && adc_valid) begin
                if (fft_s_axis_tready) begin
                    // Xilinx FFT real input in low half, imaginary input zero.
                    fft_s_axis_tdata <= {16'd0, windowed_sample};
                    fft_s_axis_tvalid <= 1'b1;
                    fft_s_axis_tlast <= sample_index == FFT_LENGTH - 1;
                    if (sample_index == FFT_LENGTH - 1) begin
                        active <= 1'b0;
                        sample_index <= {ADDRESS_WIDTH{1'b0}};
                    end else begin
                        sample_index <= sample_index + 1'b1;
                    end
                end else begin
                    // The top-level design must provide a FIFO or configure
                    // the FFT IP for a sustained sample rate if this asserts.
                    overflow <= 1'b1;
                end
            end
        end
    end

endmodule
