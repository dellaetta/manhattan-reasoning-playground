# manhattan-reasoning-playground

Hardware experiments with LLM-generated and FPGA designs.

## Projects

| Folder | What it does |
|---|---|
| `sobel/` | Sobel edge detection on an image, computed on a cloud FPGA (Manhattan Reasoning Gym SDK, Amaranth) and checked against OpenCV |
| `video/` | Grayscale and Sobel on a 65-frame video, timed on a cloud FPGA (Verilog) vs OpenCV and NumPy on the CPU, including a fused gray-to-Sobel FPGA pipeline |
| `mage/` | MAGE, a multi-agent Verilog generator, vs. a single chatbot prompt on a UART transmitter spec, scored by an independent testbench |

See each project's README for setup and commands.
