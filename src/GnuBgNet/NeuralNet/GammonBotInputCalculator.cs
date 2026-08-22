// SPDX-License-Identifier: GPL-3.0-or-later
// Input feature calculator for the GammonBot distilled neural network.
// Produces 249 features: base(100) + contact(24) per side + on_roll(1).

namespace GnuBgNet.NeuralNet;

/// <summary>
/// Computes 249 input features for the GammonBot distilled network.
/// Layout: [Player base(100)] [Player contact(24)] [Opponent base(100)] [Opponent contact(24)] [on_roll(1)]
/// The base inputs use the same encoding as gnubg (InputVec/InputVecBar).
/// The contact features match the Python _contact_features() implementation.
/// </summary>
public sealed class GammonBotInputCalculator : IInputCalculator
{
    public static readonly GammonBotInputCalculator Instance = new();

    // Same lookup tables as gnubg's InputCalculator
    private static readonly float[][] InputVec =
    [
        [0f, 0f, 0f, 0f],
        [1f, 0f, 0f, 0f],
        [0f, 1f, 0f, 0f],
        [0f, 0f, 1f, 0f],
        [0f, 0f, 1f, 0.5f],
        [0f, 0f, 1f, 1.0f],
        [0f, 0f, 1f, 1.5f],
        [0f, 0f, 1f, 2.0f],
        [0f, 0f, 1f, 2.5f],
        [0f, 0f, 1f, 3.0f],
        [0f, 0f, 1f, 3.5f],
        [0f, 0f, 1f, 4.0f],
        [0f, 0f, 1f, 4.5f],
        [0f, 0f, 1f, 5.0f],
        [0f, 0f, 1f, 5.5f],
        [0f, 0f, 1f, 6.0f],
    ];

    private static readonly float[][] InputVecBar =
    [
        [0f, 0f, 0f, 0f],
        [1f, 0f, 0f, 0f],
        [1f, 1f, 0f, 0f],
        [1f, 1f, 1f, 0f],
        [1f, 1f, 1f, 0.5f],
        [1f, 1f, 1f, 1.0f],
        [1f, 1f, 1f, 1.5f],
        [1f, 1f, 1f, 2.0f],
        [1f, 1f, 1f, 2.5f],
        [1f, 1f, 1f, 3.0f],
        [1f, 1f, 1f, 3.5f],
        [1f, 1f, 1f, 4.0f],
        [1f, 1f, 1f, 4.5f],
        [1f, 1f, 1f, 5.0f],
        [1f, 1f, 1f, 5.5f],
        [1f, 1f, 1f, 6.0f],
    ];

    // Precomputed escape table (4096 entries for 12-bit blocking patterns)
    private static readonly int[] EscapeTable = BuildEscapeTable();

    private static int[] BuildEscapeTable()
    {
        var table = new int[4096];
        for (int pattern = 0; pattern < 4096; pattern++)
        {
            int count = 0;
            for (int d1 = 1; d1 <= 6; d1++)
            {
                for (int d2 = 1; d2 <= 6; d2++)
                {
                    if (d1 == d2)
                    {
                        if (((pattern >> (d1 - 1)) & 1) == 0)
                            count++;
                    }
                    else
                    {
                        bool b1 = ((pattern >> (d1 - 1)) & 1) != 0;
                        bool b2 = ((pattern >> (d2 - 1)) & 1) != 0;
                        if (!b1 || !b2)
                            count++;
                    }
                }
            }
            table[pattern] = count;
        }
        return table;
    }

    private static int Escapes(ReadOnlySpan<uint> oppBoard, int n)
    {
        int pattern = 0;
        for (int i = 0; i < 12; i++)
        {
            int pt = n - i - 1;
            if (pt >= 0 && pt < 24 && oppBoard[pt] >= 2)
                pattern |= 1 << i;
        }
        return EscapeTable[pattern];
    }

    /// <summary>
    /// Compute 249 features for the gammonbot net. This is used for all position types.
    /// The gammonbot net is a single unified network, not position-class-specific.
    /// </summary>
    public void CalculateContactInputs(Board board, Span<float> arInput)
    {
        // Gammonbot net expects 249 inputs, but the evaluator allocates based on
        // Constants.NumContactInputs (250). We write 249 and leave the last slot unused.
        ComputeFeatures(board, arInput);
    }

    public void CalculateRaceInputs(Board board, Span<float> arInput)
        => ComputeFeatures(board, arInput);

    public void CalculateCrashedInputs(Board board, Span<float> arInput)
        => ComputeFeatures(board, arInput);

    public void BaseInputs(Board board, Span<float> arInput)
        => InputCalculator.BaseInputs(board, arInput);

    private void ComputeFeatures(Board board, Span<float> arInput)
    {
        // Player = on-roll (Bottom), Opponent = off-roll (Top)
        var player = board.Player.AsReadOnlySpan();
        var opponent = board.Opponent.AsReadOnlySpan();

        // [0-99]: Player (Bottom) base inputs
        WriteBaseInputs(player, arInput);

        // [100-123]: Player (Bottom) contact features
        WriteContactFeatures(player, opponent, arInput.Slice(100));

        // [124-223]: Opponent (Top) base inputs
        WriteBaseInputs(opponent, arInput.Slice(124));

        // [224-247]: Opponent (Top) contact features
        WriteContactFeatures(opponent, player, arInput.Slice(224));

        // [248]: On-roll flag — Player is always on roll
        arInput[248] = 1.0f;
    }

    private static void WriteBaseInputs(ReadOnlySpan<uint> board, Span<float> output)
    {
        for (int i = 0; i < 24; i++)
        {
            uint nc = Math.Min(board[i], 15);
            var vec = InputVec[nc];
            output[i * 4 + 0] = vec[0];
            output[i * 4 + 1] = vec[1];
            output[i * 4 + 2] = vec[2];
            output[i * 4 + 3] = vec[3];
        }
        {
            uint nc = Math.Min(board[24], 15);
            var vec = InputVecBar[nc];
            output[96] = vec[0];
            output[97] = vec[1];
            output[98] = vec[2];
            output[99] = vec[3];
        }
    }

    /// <summary>
    /// Compute 24 contact features for one side.
    /// Port of Python _contact_features() from gammonbot_selfplay/features.py.
    /// </summary>
    private static void WriteContactFeatures(ReadOnlySpan<uint> own, ReadOnlySpan<uint> opp, Span<float> output)
    {
        output.Slice(0, 24).Clear();

        uint totalOnBoard = 0;
        for (int i = 0; i < 24; i++) totalOnBoard += own[i];
        uint totalOwn = totalOnBoard + own[24];
        int menOff = 15 - (int)totalOwn;

        // [0-2] Men borne off (tiered)
        if (menOff > 10)
        {
            output[0] = 1.0f;
            output[1] = 1.0f;
            output[2] = (menOff - 10) / 5.0f;
        }
        else if (menOff > 5)
        {
            output[0] = 1.0f;
            output[1] = (menOff - 5) / 5.0f;
        }
        else if (menOff > 0)
        {
            output[0] = menOff / 5.0f;
        }

        // Find key positions
        int backChequer = -1;
        for (int i = 23; i >= 0; i--)
        {
            if (own[i] > 0) { backChequer = i; break; }
        }

        int backAnchor = -1;
        for (int i = 23; i >= 0; i--)
        {
            if (own[i] >= 2) { backAnchor = i; break; }
        }

        int forwardAnchor = -1;
        for (int i = 0; i < 24; i++)
        {
            if (own[i] >= 2) { forwardAnchor = i; break; }
        }

        int oppBack = -1;
        for (int i = 23; i >= 0; i--)
        {
            if (opp[i] > 0) { oppBack = i; break; }
        }

        // [3] Break contact
        if (oppBack >= 0)
        {
            int contactPips = 0;
            for (int i = 0; i < 24; i++)
            {
                if (own[i] > 0 && i > (23 - oppBack))
                    contactPips += (int)own[i] * (i - (23 - oppBack));
            }
            output[3] = contactPips / 152.0f;
        }

        // [4] Back chequer
        output[4] = backChequer >= 0 ? backChequer / 24.0f : 0.0f;

        // [5] Back anchor
        output[5] = backAnchor >= 0 ? backAnchor / 24.0f : 0.0f;

        // [6] Forward anchor
        if (forwardAnchor >= 0)
            output[6] = forwardAnchor >= 18 ? (forwardAnchor - 18) / 6.0f : 0.0f;
        else
            output[6] = 2.0f;

        // [7] Pip loss
        float pipLoss = 0;
        for (int i = 0; i < 24; i++)
        {
            if (opp[i] != 1) continue;
            int ourTarget = 23 - i;
            int reachRolls = 0;
            for (int d = 1; d <= 6; d++)
            {
                int src = ourTarget + d;
                if (src < 24 && own[src] > 0) reachRolls += 6;
                else if (src == 24 && own[24] > 0) reachRolls += 6;
            }
            for (int d1 = 1; d1 <= 6; d1++)
            {
                for (int d2 = d1 + 1; d2 <= 6; d2++)
                {
                    int src = ourTarget + d1 + d2;
                    if (src >= 0 && src < 24 && own[src] > 0)
                    {
                        int mid1 = ourTarget + d1;
                        int mid2 = ourTarget + d2;
                        if ((mid1 >= 0 && mid1 < 24 && opp[23 - mid1] < 2) ||
                            (mid2 >= 0 && mid2 < 24 && opp[23 - mid2] < 2))
                            reachRolls += 2;
                    }
                }
            }
            pipLoss += reachRolls * (ourTarget + 1);
        }
        output[7] = MathF.Min(pipLoss / 5000.0f, 1.0f);

        // [8-9] Hit probability proxies
        int oppBlots = 0;
        for (int i = 0; i < 24; i++)
        {
            if (opp[i] == 1) oppBlots++;
        }
        output[8] = MathF.Min(oppBlots / 6.0f, 1.0f);
        output[9] = MathF.Min(Math.Max(oppBlots - 2, 0) / 6.0f, 1.0f);

        // [10] Back escapes
        if (backChequer >= 0 && oppBack >= 0)
        {
            int escPos = 23 - backChequer;
            output[10] = Escapes(opp, escPos) / 36.0f;
        }
        else
        {
            output[10] = 1.0f;
        }

        // [11-12] Containment of opponent's back
        if (oppBack >= 0)
        {
            float oppEsc = Escapes(own, oppBack) / 36.0f;
            output[11] = 1.0f - oppEsc;
            output[12] = output[11] * output[11];
        }

        // [13-14] Containment within home board
        if (oppBack >= 0 && oppBack <= 5)
        {
            float oppEscHome = Escapes(own, oppBack) / 36.0f;
            output[13] = 1.0f - oppEscHome;
            output[14] = output[13] * output[13];
        }

        // [15] Mobility
        float mobility = 0;
        for (int i = 0; i < 24; i++)
        {
            if (own[i] == 0) continue;
            for (int d = 1; d <= 6; d++)
            {
                int target = i - d;
                if (target >= 0 && target < 24)
                {
                    if (opp[23 - target] < 2)
                        mobility += own[i];
                }
                else if (target < 0)
                {
                    mobility += own[i];
                }
            }
        }
        output[15] = MathF.Min(mobility / 600.0f, 1.0f);

        // [16] Positional variance
        if (totalOnBoard > 0)
        {
            float avgPos = 0;
            for (int i = 0; i < 24; i++) avgPos += i * own[i];
            avgPos /= totalOnBoard;
            float variance = 0;
            for (int i = 0; i < 24; i++)
            {
                if (own[i] > 0)
                    variance += own[i] * (i - avgPos) * (i - avgPos);
            }
            variance /= totalOnBoard;
            output[16] = variance / 400.0f;
        }

        // [17] Bar entry difficulty
        if (own[24] > 0)
        {
            int blocked = 0;
            for (int i = 0; i < 6; i++)
            {
                if (opp[i] >= 2) blocked++;
            }
            output[17] = blocked / 6.0f;
        }

        // [18] Entry failure probability
        if (own[24] > 0)
        {
            int blocked = 0;
            for (int i = 0; i < 6; i++)
            {
                if (opp[i] >= 2) blocked++;
            }
            float failOne = blocked / 6.0f;
            output[18] = 1.0f - (1.0f - failOne) * (1.0f - failOne);
        }

        // [19] Timing
        float ownPips = 0;
        for (int i = 0; i < 24; i++) ownPips += i * own[i];
        ownPips += own[24] * 25;
        float timingRaw = ownPips;
        for (int i = 6; i < 24; i++)
        {
            if (own[i] > 0) timingRaw += 2 * own[i];
        }
        output[19] = MathF.Min(timingRaw / 100.0f, 1.0f);

        // [20] Backbone (prime connectivity)
        if (totalOnBoard > 0)
        {
            Span<int> anchors = stackalloc int[24];
            int anchorCount = 0;
            for (int i = 0; i < 24; i++)
            {
                if (own[i] >= 2) anchors[anchorCount++] = i;
            }
            if (anchorCount >= 2)
            {
                int maxGap = 0;
                for (int j = 0; j < anchorCount - 1; j++)
                {
                    int gap = anchors[j + 1] - anchors[j];
                    if (gap > maxGap) maxGap = gap;
                }
                output[20] = Math.Max(0.0f, 1.0f - maxGap / 12.0f);
            }
        }

        // [21-22] Backgame strength
        int deepAnchors = 0;
        int deepMen = 0;
        for (int i = 18; i < 24; i++)
        {
            if (own[i] >= 2) deepAnchors++;
            deepMen += (int)own[i];
        }
        if (deepAnchors >= 2)
            output[21] = MathF.Min((deepMen - 3) / 4.0f, 1.0f);
        if (deepAnchors >= 1)
            output[22] = MathF.Min(deepMen / 8.0f, 1.0f);

        // [23] Free pips before contact
        if (oppBack >= 0)
        {
            int free = 0;
            for (int i = 0; i < 24; i++)
            {
                if (own[i] > 0 && i < (23 - oppBack))
                    free += (int)own[i] * (i + 1);
            }
            output[23] = MathF.Min(free / 100.0f, 1.0f);
        }
    }
}
