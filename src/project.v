/*
 * tt_um_kureshi_attention
 * SPDX-License-Identifier: Apache-2.0
 *
 * Single query attention, d=4. q,k are int4, v and out are int8.
 * Keys/values are streamed in by the host one token at a time and softmax is
 * done online (running max + rescale), so nothing is buffered on chip.
 * Weights are base 2 with 2 fractional bits: w = 2^-(d/4), d = m - x.
 *
 * See README for the host protocol.
 */
`default_nettype none

module tt_um_kureshi_attention (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,   // 0: stb, 3:1: op
    output wire [7:0] uio_out,  // 4: busy, 5: out_valid, 6: err, 7: need_v
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
    wire rst = ~rst_n;

    // stb comes from the mcu, sync it and look for the rising edge
    reg [2:0] stb_s;
    always @(posedge clk) begin
        if (rst) stb_s <= 0;
        else     stb_s <= {stb_s[1:0], uio_in[0]};
    end
    wire stb_rise = stb_s[1] & ~stb_s[2];
    wire [2:0] op_in = uio_in[3:1];

    localparam OP_CFG2 = 3'd0;
    localparam OP_LOADQ = 3'd1;
    localparam OP_CFG = 3'd2;
    localparam OP_RESET = 3'd3;
    localparam OP_PUSHK = 3'd4;
    localparam OP_PUSHV = 3'd5;
    localparam OP_GET = 3'd6;
    localparam OP_RUN = 3'd7;

    // run mode phases
    localparam P_Q = 2'd0, P_TOK = 2'd1, P_OUT = 2'd2;

    localparam S_IDLE     = 4'd0;
    localparam S_DOT      = 4'd1;
    localparam S_DECIDE   = 4'd2;
    localparam S_RS_LOAD  = 4'd3;
    localparam S_MUL      = 4'd4;
    localparam S_RS_SHR   = 4'd5;
    localparam S_RS_STORE = 4'd6;
    localparam S_AC_STORE = 4'd7;
    localparam S_TOK_END  = 4'd8;
    localparam S_DIV_ROT  = 4'd9;
    localparam S_DIV_LOAD = 4'd10;
    localparam S_DIV      = 4'd11;
    localparam S_DIV_DONE = 4'd12;
    localparam S_UNROT    = 4'd13;

    reg [3:0] state;
    reg ret_rs;               // where S_MUL goes when done (rescale or accumulate)
    reg [15:0] q_r, k_r;
    reg [2:0] sh;
    reg qb, kb;
    reg [3:0] kthr;           // skip token if w < 2^-kthr, 0 = never skip
    reg need_v;
    reg signed [9:0] s;       // q.k
    reg [2:0] j;
    reg signed [11:0] m;      // running max (2 frac bits)
    reg have_max;
    reg [15:0] l;             // sum of weights, max 256*255 so 16 bits is enough
    // 4 accumulators kept as a ring, acc_r[23:0] is the one we work on.
    // rotating is cheaper than a 4:1 mux on 24 bit regs.
    // worst case |acc| = 256*128*255 which just fits in 24 bits
    reg [95:0] acc_r;
    reg [1:0] rp;             // how far the ring is rotated
    reg [7:0] t_cnt;
    reg [23:0] A;
    reg [24:0] P_hi;
    reg [8:0] P_lo;
    reg [3:0] mcnt;
    reg [4:0] dcnt;
    reg [5:0] shcnt;
    reg [1:0] g;
    reg sgn;
    reg [7:0] out_byte;
    reg out_valid, err;

    // run mode
    reg run;
    reg [1:0] phase, oc;
    reg [2:0] heads_m1, h_cnt;
    reg bidx;                 // which byte of q/k is next
    reg [7:0] run_n;

    // 2^(-f/4) * 256
    function [8:0] lut(input [1:0] f);
        case (f)
            2'd0: lut = 9'd256;
            2'd1: lut = 9'd215;
            2'd2: lut = 9'd181;
            default: lut = 9'd152;
        endcase
    endfunction

    wire signed [3:0] qj = q_r[4*j[1:0] +: 4];
    wire signed [3:0] kj = k_r[4*j[1:0] +: 4];
    wire signed [7:0] prod = qj * kj;

    // logit x = s/2^sh with 2 fractional bits
    wire signed [11:0] s12 = {s, 2'b00};
    wire signed [11:0] x = s12 >>> sh;
    wire [11:0] dpos = x - m;     // only used when x > m
    wire [11:0] dneg = m - x;     // only used when x <= m
    wire [8:0] w = lut(dneg[1:0]) >> dneg[11:2];
    // rescale shift = 8 + d/4. past 26 everything is shifted out anyway
    wire [5:0] shc = (dpos[11:2] > 10'd26) ? 6'd34 : (6'd8 + {1'b0, dpos[6:2]});

    // shift-add multiplier step (A signed, P_lo unsigned)
    wire [24:0] a25 = {A[23], A};
    wire [24:0] msum = P_lo[0] ? (P_hi + a25) : P_hi;

    wire [23:0] head = acc_r[23:0];
    wire [95:0] rot = {acc_r[23:0], acc_r[95:24]};
    wire [23:0] absh = head[23] ? (~head + 24'd1) : head;

    // restoring divider, divisor starts at l<<8 so we get 9 quotient bits
    wire [24:0] dd = {1'b0, A} - P_hi;
    wire ge = ~dd[24];

    wire busy = (state != S_IDLE);

    // command mode: only take commands when idle (RESET always works)
    wire cmd_en = stb_rise & ~run & ((state == S_IDLE) | (op_in == OP_RESET));
    wire do_reset = cmd_en & (op_in == OP_RESET);
    wire do_run = cmd_en & (op_in == OP_RUN) & (ui_in != 8'd0);
    // run mode: every strobe is a byte or a pop, op is ignored
    wire run_evt = stb_rise & (state == S_IDLE) & run;
    wire head_next = run_evt & (phase == P_OUT) & out_valid & (oc == 2'd3) & (h_cnt != heads_m1);
    wire seq_clr = rst | do_reset | do_run | head_next;
    wire [23:0] vbyte = {{16{ui_in[7]}}, ui_in};

    always @(posedge clk) begin
        case (state)
            S_IDLE: ;

            // q.k, one element per cycle
            S_DOT: begin
                s <= s + {{2{prod[7]}}, prod};
                j <= j + 3'd1;
                if (j == 3'd3) begin
                    j <= 0;
                    state <= S_DECIDE;
                end
            end

            S_DECIDE: begin
                j <= 0;
                if (!have_max) begin
                    // first token
                    m <= x;
                    have_max <= 1'b1;
                    need_v <= 1'b1;
                    state <= S_IDLE;
                end else if (x > m) begin
                    state <= S_RS_LOAD;   // new max, rescale first. m is updated at the end
                end else if (kthr != 4'd0 && dneg[11:2] >= {6'd0, kthr}) begin
                    state <= S_TOK_END;   // too small, skip v
                end else begin
                    need_v <= 1'b1;
                    state <= S_IDLE;
                end
            end

            // new max: multiply l and the 4 accs by 2^-(d/4).
            // j=0 is l, j=1..4 are the accs (ring rotates once per acc)
            S_RS_LOAD: begin
                A <= (j == 3'd0) ? {8'd0, l} : head;
                P_hi <= 0;
                P_lo <= lut(dpos[1:0]);
                mcnt <= 0;
                shcnt <= shc;
                ret_rs <= 1'b1;
                state <= S_MUL;
            end

            // 9 cycles, shared between rescale and v accumulate
            S_MUL: begin
                P_hi <= {msum[24], msum[24:1]};
                P_lo <= {msum[0], P_lo[8:1]};
                mcnt <= mcnt + 4'd1;
                if (mcnt == 4'd8)
                    state <= ret_rs ? S_RS_SHR : S_AC_STORE;
            end

            // arithmetic shift right by shc, 1 bit per cycle (no barrel shifter)
            // TODO: the first 8 shifts could just be a bit select
            S_RS_SHR: begin
                if (shcnt != 0) begin
                    {P_hi, P_lo} <= {P_hi[24], P_hi, P_lo[8:1]};
                    shcnt <= shcnt - 6'd1;
                end else begin
                    state <= S_RS_STORE;
                end
            end

            S_RS_STORE: begin
                if (j == 3'd0) begin
                    l <= {P_hi[6:0], P_lo};
                end else begin
                    acc_r <= {P_hi[14:0], P_lo, acc_r[95:24]};
                    rp <= rp + 2'd1;
                end
                if (j == 3'd4) begin
                    j <= 0;
                    m <= x;
                    need_v <= 1'b1;
                    state <= S_IDLE;
                end else begin
                    j <= j + 3'd1;
                    state <= S_RS_LOAD;
                end
            end

            // acc[j] += w*v[j], one per v byte. add w to l after the last one
            S_AC_STORE: begin
                acc_r <= {head + {{7{P_hi[7]}}, P_hi[7:0], P_lo}, acc_r[95:24]};
                rp <= rp + 2'd1;
                if (j == 3'd3) begin
                    l <= l + {7'd0, w};
                    j <= 0;
                    state <= S_TOK_END;
                end else begin
                    j <= j + 3'd1;
                    state <= S_IDLE;
                end
            end

            S_TOK_END: begin
                t_cnt <= t_cnt + 8'd1;
                need_v <= 1'b0;
                state <= S_IDLE;
                // in run mode go straight to the divide after the last token
                if (run && (t_cnt + 8'd1 == run_n)) begin
                    phase <= P_OUT;
                    oc <= 0;
                    g <= 0;
                    out_valid <= 1'b0;
                    state <= S_DIV_ROT;
                end
            end

            // out = round(acc[g] / l), saturated to int8
            S_DIV_ROT: begin
                if (rp != g) begin
                    acc_r <= rot;
                    rp <= rp + 2'd1;
                end else begin
                    state <= S_DIV_LOAD;
                end
            end

            S_DIV_LOAD: begin
                if (l == 16'd0) begin
                    out_byte <= 0;
                    state <= S_UNROT;
                end else begin
                    sgn <= head[23];
                    A <= absh + {9'd0, l[15:1]};   // + l/2 for rounding
                    P_hi <= {1'b0, l, 8'd0};
                    P_lo <= 0;                     // quotient goes here
                    dcnt <= 0;
                    state <= S_DIV;
                end
            end

            S_DIV: begin
                if (ge) A <= dd[23:0];
                P_lo <= {P_lo[7:0], ge};
                P_hi <= {1'b0, P_hi[24:1]};
                dcnt <= dcnt + 5'd1;
                if (dcnt == 5'd8) state <= S_DIV_DONE;
            end

            S_DIV_DONE: begin
                if (sgn) out_byte <= (P_lo > 9'd128) ? 8'h80 : (~P_lo[7:0] + 8'd1);
                else     out_byte <= (P_lo > 9'd127) ? 8'h7F : P_lo[7:0];
                state <= S_UNROT;
            end

            // put the ring back to rp=0 so acc[0] is at the head again
            S_UNROT: begin
                if (rp != 2'd0) begin
                    acc_r <= rot;
                    rp <= rp + 2'd1;
                end else begin
                    out_valid <= 1'b1;
                    state <= S_IDLE;
                end
            end

            default: state <= S_IDLE;
        endcase

        if (run_evt) begin
            if (phase == P_Q) begin
                q_r[8*bidx +: 8] <= ui_in;
                if (bidx) begin
                    bidx <= 0;
                    phase <= P_TOK;
                end else begin
                    bidx <= 1'b1;
                end
            end else if (phase == P_TOK) begin
                if (need_v) begin
                    // v byte
                    A <= vbyte;
                    P_hi <= 0;
                    P_lo <= w;
                    mcnt <= 0;
                    ret_rs <= 1'b0;
                    state <= S_MUL;
                end else begin
                    // k byte
                    k_r[8*bidx +: 8] <= ui_in;
                    if (bidx) begin
                        bidx <= 0;
                        s <= 0;
                        j <= 0;
                        state <= S_DOT;
                    end else begin
                        bidx <= 1'b1;
                    end
                end
            end else if (out_valid) begin
                // pop an output
                out_valid <= 1'b0;
                oc <= oc + 2'd1;
                if (oc == 2'd3) begin
                    if (h_cnt == heads_m1) begin
                        run <= 1'b0;
                    end else begin
                        h_cnt <= h_cnt + 3'd1;
                        phase <= P_Q;
                        bidx <= 0;
                    end
                end else begin
                    g <= oc + 2'd1;
                    state <= S_DIV_ROT;
                end
            end
        end else if (cmd_en) begin
            case (op_in)
                OP_LOADQ: begin
                    q_r[8*qb +: 8] <= ui_in;
                    qb <= ~qb;
                end
                OP_CFG: begin
                    sh <= ui_in[2:0];
                    heads_m1 <= ui_in[5:3];
                end
                OP_RESET: begin
                    state <= S_IDLE;
                    err <= 1'b0;
                    qb <= 0;
                    kb <= 0;
                    out_valid <= 1'b0;
                    run <= 1'b0;
                end
                OP_CFG2: kthr <= ui_in[3:0];
                OP_PUSHK: begin
                    k_r[8*kb +: 8] <= ui_in;
                    kb <= ~kb;
                    if (kb) begin
                        if (t_cnt == 8'd255) begin
                            err <= 1'b1;
                        end else begin
                            s <= 0;
                            j <= 0;
                            state <= S_DOT;
                        end
                    end
                end
                OP_PUSHV: begin
                    if (need_v) begin
                        A <= vbyte;
                        P_hi <= 0;
                        P_lo <= w;
                        mcnt <= 0;
                        ret_rs <= 1'b0;
                        state <= S_MUL;
                    end
                end
                OP_GET: begin
                    g <= ui_in[1:0];
                    out_valid <= 1'b0;
                    state <= S_DIV_ROT;
                end
                OP_RUN: begin
                    if (ui_in == 8'd0) begin
                        err <= 1'b1;
                    end else begin
                        run <= 1'b1;
                        phase <= P_Q;
                        h_cnt <= 0;
                        run_n <= ui_in;
                        bidx <= 0;
                        oc <= 0;
                        out_valid <= 1'b0;
                    end
                end
                default: ;
            endcase
        end

        // new sequence / new head: clear the accumulators
        if (seq_clr) begin
            acc_r <= 0;
            l <= 0;
            have_max <= 1'b0;
            t_cnt <= 0;
            rp <= 0;
            need_v <= 1'b0;
        end

        if (rst) begin
            state <= S_IDLE;
            sh <= 3'd4;
            qb <= 0;
            kb <= 0;
            kthr <= 0;
            out_valid <= 0;
            err <= 0;
            run <= 0;
            phase <= P_Q;
            oc <= 0;
            heads_m1 <= 0;
            h_cnt <= 0;
            bidx <= 0;
        end
    end

    assign uo_out = out_byte;
    assign uio_out = {need_v, err, out_valid, busy, 4'b0000};
    assign uio_oe = 8'hF0;

    wire _unused = &{ena, uio_in[7:4], 1'b0};

endmodule
