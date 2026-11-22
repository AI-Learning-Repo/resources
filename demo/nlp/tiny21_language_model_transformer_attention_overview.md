# Tiny-2.1: Language Model, Transformer, and Attention

This diagram separates the **complete language-model workflow**, the **Transformer backbone**, and the **attention mechanism inside each block**. It also shows where training-only operations belong.

```mermaid
flowchart TD
    subgraph Pipeline["LANGUAGE-MODEL PIPELINE — text generation"]
        direction TB
        Prompt["Prompt text: e.g. what is 2+2?"] --> Tok["Character tokenizer: text to IDs"]

        subgraph Neural["NEURAL LANGUAGE MODEL — Tiny-2.1"]
            direction TB
            Emb["Token embedding + learned position embedding, width 96"]

            subgraph Backbone["TRANSFORMER BACKBONE — 4 decoder blocks"]
                direction TB
                In["Input to one Transformer block"]
                N1["RMS-style normalization, n1"]

                subgraph Attn["SELF-ATTENTION SUBLAYER — four parallel heads"]
                    direction TB
                    QKV["Learned Q, K and V projections"]
                    Split["Split into 4 heads, 24 dimensions each"]
                    Scores["Scaled scores: Q × K-transpose / sqrt(24)"]
                    Causal["Causal mask: future positions blocked"]
                    Soft["Softmax over allowed key positions"]
                    Weighted["Weighted sum of V per head"]
                    Merge["Concatenate 4 heads + output projection o"]
                    QKV --> Split --> Scores --> Causal --> Soft --> Weighted --> Merge
                end

                R1["Residual addition"]
                N2["RMS-style normalization, n2"]
                FFN["Feed-forward network: 96 → 256 → 96, ReLU"]
                R2["Residual addition"]

                In --> N1 --> QKV
                In -. "skip connection" .-> R1
                Merge --> R1 --> N2 --> FFN --> R2
                R1 -. "skip connection" .-> R2
            end

            FinalNorm["Final normalization, nf"]
            Logits["Tied output projection: 97 next-character logits"]

            Emb --> In
            R2 --> FinalNorm --> Logits
        end

        Tok --> Emb
        Logits --> Choose["Select next character, e.g. argmax"]
        Choose --> Decode["Decode token ID to character"]
        Decode --> Stop{"Newline predicted?"}
        Stop -- "No: append character and repeat" --> Prompt
        Stop -- "Yes" --> Answer["Finished answer"]
    end

    subgraph Training["TRAINING ONLY — outside the Transformer layers"]
        direction TB
        Pairs["Example: question + newline + answer + newline"]
        Shift["Tokenize; shift input and next-character targets"]
        LossMask["Loss mask: 0 for question targets, 1 for answer targets"]
        Loss["Masked next-character cross-entropy loss"]
        Update["Optimizer updates neural-network weights"]
        Pairs --> Shift --> LossMask --> Loss --> Update
    end

    Shift -. "input tokens for training" .-> Emb
    Logits -. "predicted logits during training" .-> Loss
```

## Three boundaries to remember

| Level | What it does | In Tiny-2.1 |
|---|---|---|
| **Language-model workflow** | Converts text to tokens, predicts the next token, then decodes and repeats | Character-by-character question answering |
| **Transformer backbone** | Builds contextual token representations with repeated blocks | Four decoder blocks |
| **Attention sublayer** | Uses learned queries, keys and values to combine information from allowed earlier positions | Four causal attention heads of width 24 per block |

**Important distinctions:**

- The similarity-only calculation `softmax(X × Xᵀ) × X` is a **teaching stepping stone**, not an extra layer that Tiny-2.1 runs before Q/K/V attention.
- The **causal attention mask** blocks future-token information inside each attention head. The separate **training loss mask** decides which target predictions count toward the training objective.
- Actual Tiny-2.1 uses **RMS-style normalization**, not conventional mean-centered LayerNorm.
- In the class visualizations, 3D vectors keep arithmetic readable. The real model uses width 96, split into four 24D heads.
- The answer `4` or `4.` in a teaching example is illustrative. A trained model may generate a longer response, such as “The answer is 4.”
