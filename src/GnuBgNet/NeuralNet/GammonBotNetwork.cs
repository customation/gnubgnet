// SPDX-License-Identifier: GPL-3.0-or-later
// GammonBot distilled neural network: 249→512→512→512→5 (ReLU + softmax)
// Trained via supervised distillation on gnubg 2-ply evaluations.

using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace GnuBgNet.NeuralNet;

/// <summary>
/// GammonBot distilled neural network.
/// Architecture: 3 hidden layers (512 units each) with ReLU activation, softmax output.
/// Trained to replicate gnubg 2-ply evaluation quality in a single forward pass.
/// </summary>
public sealed class GammonBotNetwork : INeuralNetwork
{
    public int InputCount => 249;
    public int HiddenCount => 512;
    public int OutputCount => Constants.NumOutputs; // 5
    public float BetaHidden => 1.0f;
    public float BetaOutput => 1.0f;
    public bool Trained => true;

    // Weights: [rows × cols] stored row-major
    private readonly float[] _w0; // [512 × 249]
    private readonly float[] _b0; // [512]
    private readonly float[] _w1; // [512 × 512]
    private readonly float[] _b1; // [512]
    private readonly float[] _w2; // [512 × 512]
    private readonly float[] _b2; // [512]
    private readonly float[] _wOut; // [5 × 512]
    private readonly float[] _bOut; // [5]

    private GammonBotNetwork(
        float[] w0, float[] b0,
        float[] w1, float[] b1,
        float[] w2, float[] b2,
        float[] wOut, float[] bOut)
    {
        _w0 = w0; _b0 = b0;
        _w1 = w1; _b1 = b1;
        _w2 = w2; _b2 = b2;
        _wOut = wOut; _bOut = bOut;
    }

    /// <summary>
    /// Load from the binary format exported by the Python script.
    /// Format: [layer_count(int32)] then for each layer: [rows(int32), cols(int32), weights(float32[]), bias(float32[])]
    /// </summary>
    public static GammonBotNetwork LoadBinary(string path)
    {
        using var fs = File.OpenRead(path);
        using var reader = new BinaryReader(fs);

        int layerCount = reader.ReadInt32();
        if (layerCount != 4)
            throw new InvalidDataException($"Expected 4 layers, got {layerCount}");

        var layers = new (float[] weights, float[] bias)[4];
        for (int i = 0; i < 4; i++)
        {
            int rows = reader.ReadInt32();
            int cols = reader.ReadInt32();
            var weights = new float[rows * cols];
            for (int j = 0; j < weights.Length; j++)
                weights[j] = reader.ReadSingle();
            var bias = new float[rows];
            for (int j = 0; j < bias.Length; j++)
                bias[j] = reader.ReadSingle();
            layers[i] = (weights, bias);
        }

        return new GammonBotNetwork(
            layers[0].weights, layers[0].bias,
            layers[1].weights, layers[1].bias,
            layers[2].weights, layers[2].bias,
            layers[3].weights, layers[3].bias);
    }

    /// <summary>
    /// Forward pass: input → Linear+ReLU → Linear+ReLU → Linear+ReLU → Linear+Softmax → output
    /// </summary>
    public void Evaluate(ReadOnlySpan<float> input, Span<float> output, NNState? state = null)
    {
        Span<float> h0 = stackalloc float[512];
        Span<float> h1 = stackalloc float[512];
        Span<float> h2 = stackalloc float[512];

        // Layer 0: 249 → 512 + ReLU
        LinearRelu(input, _w0, _b0, h0, 512, InputCount);

        // Layer 1: 512 → 512 + ReLU
        LinearRelu(h0, _w1, _b1, h1, 512, 512);

        // Layer 2: 512 → 512 + ReLU
        LinearRelu(h1, _w2, _b2, h2, 512, 512);

        // Output: 512 → 5 + Softmax
        LinearSoftmax(h2, _wOut, _bOut, output, OutputCount, 512);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LinearRelu(ReadOnlySpan<float> input, float[] weights, float[] bias,
        Span<float> output, int rows, int cols)
    {
        for (int r = 0; r < rows; r++)
        {
            float sum = bias[r] +
                TensorPrimitives.Dot(input.Slice(0, cols), weights.AsSpan(r * cols, cols));
            output[r] = sum > 0 ? sum : 0; // ReLU
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LinearSoftmax(ReadOnlySpan<float> input, float[] weights, float[] bias,
        Span<float> output, int rows, int cols)
    {
        float maxVal = float.MinValue;
        for (int r = 0; r < rows; r++)
        {
            float sum = bias[r] +
                TensorPrimitives.Dot(input.Slice(0, cols), weights.AsSpan(r * cols, cols));
            output[r] = sum;
            if (sum > maxVal) maxVal = sum;
        }

        // Numerically stable softmax
        float expSum = 0;
        for (int r = 0; r < rows; r++)
        {
            output[r] = MathF.Exp(output[r] - maxVal);
            expSum += output[r];
        }
        for (int r = 0; r < rows; r++)
            output[r] /= expSum;
    }
}
