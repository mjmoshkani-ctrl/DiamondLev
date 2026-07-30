`timescale 1ns / 1ps

// DiamondLev FPGA lock-in datapath.
//
// A Xilinx DDS Compiler (or equivalent sine/cosine LUT) should consume
// phase_word and return the signed Q1.(REF_WIDTH-1) reference inputs. Keeping
// the DDS outside this module makes the signal-processing core portable and
// allows the same phase accumulator to drive an ASG reference output.
module diamondlev_lockin_core #(
    parameter integer ADC_WIDTH = 14,
    parameter integer REF_WIDTH = 16,
    parameter integer ACC_WIDTH = 48,
    parameter integer OUTPUT_WIDTH = 32
) (
    input  wire                         clk,
    input  wire                         reset_n,
    input  wire                         enable,
    input  wire                         input_select,
    input  wire signed [ADC_WIDTH-1:0]  adc_in1,
    input  wire signed [ADC_WIDTH-1:0]  adc_in2,

    input  wire [31:0]                  phase_increment,
    input  wire [31:0]                  phase_offset,
    output wire [31:0]                  phase_word,
    input  wire signed [REF_WIDTH-1:0]  reference_cos,
    input  wire signed [REF_WIDTH-1:0]  reference_sin,

    // One-pole low-pass: accumulator += (sample - accumulator) / 2^filter_shift.
    input  wire [4:0]                   filter_shift,
    input  wire [15:0]                  output_decimation,

    output reg signed [OUTPUT_WIDTH-1:0] x_out,
    output reg signed [OUTPUT_WIDTH-1:0] y_out,
    output reg                           output_strobe
);

    localparam integer MIX_WIDTH = ADC_WIDTH + REF_WIDTH;

    reg [31:0] phase_accumulator;
    reg [15:0] decimation_counter;
    reg signed [ACC_WIDTH-1:0] i_accumulator;
    reg signed [ACC_WIDTH-1:0] q_accumulator;

    wire signed [ADC_WIDTH-1:0] selected_adc =
        input_select ? adc_in2 : adc_in1;
    wire signed [MIX_WIDTH-1:0] i_product = selected_adc * reference_cos;
    wire signed [MIX_WIDTH-1:0] q_product_unnegated =
        selected_adc * reference_sin;
    wire signed [MIX_WIDTH-1:0] q_product = -q_product_unnegated;
    wire signed [ACC_WIDTH-1:0] i_extended =
        {{(ACC_WIDTH-MIX_WIDTH){i_product[MIX_WIDTH-1]}}, i_product};
    wire signed [ACC_WIDTH-1:0] q_extended =
        {{(ACC_WIDTH-MIX_WIDTH){q_product[MIX_WIDTH-1]}}, q_product};
    wire signed [ACC_WIDTH-1:0] i_delta = i_extended - i_accumulator;
    wire signed [ACC_WIDTH-1:0] q_delta = q_extended - q_accumulator;
    wire [15:0] effective_decimation =
        output_decimation == 16'd0 ? 16'd1 : output_decimation;

    assign phase_word = phase_accumulator + phase_offset;

    always @(posedge clk) begin
        if (!reset_n) begin
            phase_accumulator <= 32'd0;
            decimation_counter <= 16'd0;
            i_accumulator <= {ACC_WIDTH{1'b0}};
            q_accumulator <= {ACC_WIDTH{1'b0}};
            x_out <= {OUTPUT_WIDTH{1'b0}};
            y_out <= {OUTPUT_WIDTH{1'b0}};
            output_strobe <= 1'b0;
        end else if (!enable) begin
            phase_accumulator <= 32'd0;
            decimation_counter <= 16'd0;
            i_accumulator <= {ACC_WIDTH{1'b0}};
            q_accumulator <= {ACC_WIDTH{1'b0}};
            x_out <= {OUTPUT_WIDTH{1'b0}};
            y_out <= {OUTPUT_WIDTH{1'b0}};
            output_strobe <= 1'b0;
        end else begin
            phase_accumulator <= phase_accumulator + phase_increment;
            i_accumulator <= i_accumulator + (i_delta >>> filter_shift);
            q_accumulator <= q_accumulator + (q_delta >>> filter_shift);
            output_strobe <= 1'b0;

            if (decimation_counter >= effective_decimation - 16'd1) begin
                decimation_counter <= 16'd0;
                // Remove the Q1.(REF_WIDTH-1) reference scale. The ARM side
                // applies ADC calibration before displaying volts.
                x_out <= i_accumulator >>> (REF_WIDTH - 1);
                y_out <= q_accumulator >>> (REF_WIDTH - 1);
                output_strobe <= 1'b1;
            end else begin
                decimation_counter <= decimation_counter + 16'd1;
            end
        end
    end

endmodule
