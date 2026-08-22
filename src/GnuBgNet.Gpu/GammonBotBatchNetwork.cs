// SPDX-License-Identifier: GPL-3.0-or-later
// Batch wrapper for the GammonBot distilled neural network.

using GnuBgNet.NeuralNet;

namespace GnuBgNet.Gpu;

/// <summary>
/// Batch evaluation wrapper for <see cref="GammonBotNetwork"/>.
/// Loops over positions calling single Evaluate per position.
/// </summary>
public sealed class GammonBotBatchNetwork : IBatchNeuralNetwork
{
    private readonly GammonBotNetwork _net;

    public GammonBotBatchNetwork(GammonBotNetwork net) => _net = net;

    public int InputCount => _net.InputCount;
    public int HiddenCount => _net.HiddenCount;
    public int OutputCount => _net.OutputCount;
    public float BetaHidden => _net.BetaHidden;
    public float BetaOutput => _net.BetaOutput;
    public bool Trained => _net.Trained;

    public void Evaluate(ReadOnlySpan<float> input, Span<float> output, NNState? state = null)
        => _net.Evaluate(input, output, state);

    public void EvaluateBatch(ReadOnlySpan<float> batchedInput, Span<float> batchedOutput, int batchSize)
    {
        int inSize = InputCount;
        int outSize = OutputCount;

        for (int i = 0; i < batchSize; i++)
        {
            var input = batchedInput.Slice(i * inSize, inSize);
            var output = batchedOutput.Slice(i * outSize, outSize);
            _net.Evaluate(input, output);
        }
    }
}
