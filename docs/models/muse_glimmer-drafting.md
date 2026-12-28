# Muse Glimmer 1.5 30B drafting

How [Muse Glimmer 1.5 30B](muse_glimmer.md#drafting) drafts tokens with the DFlash 2 drafter of its pack.

## Windows

The pack's drafter is the release's assistant: five layers over a block of 16 rows, the model's last pick and 15 mask
rows, which read keys and values made from the model's residual after layers 1, 13, 25, 37 and 49. The block's rows go
through the model's own output head and a candidate selector that walks one token a row. The model verifies the drafts
in its next window, so a draft changes the speed and never what the text is drawn from.

- `--spec N` caps the window at N rows, `--spec 0` turns the drafter off. The default is the block, 16.
- The engine picks each window's size from the drafts' stated chances and the measured cost of a window.
- Where a prompt-lookup draft is likelier to pay, the window takes it instead.
- A sampled request with `top_k` up to 64 and no `seed` has the selector draw each draft from its own distribution at
  the request's temperature. The window keeps a draft with probability min(1, p / q), p the model's chance of it and
  q the selector's, and draws from what is left of p otherwise: every token has the model's distribution, and more
  drafts are kept than where the model's own draw must be the drafter's best guess.
- That holds only where no draw goes untested because of its own value or of a draw after it. A window of drawn
  drafts therefore grows a draft at a time, by the chances of the drafts before, and nothing else about the round is
  chosen by the draws: a lookup draft and the tree below are weighed against what the drafter's best guesses promise.
- A request with a `seed`, a greedy one or one with a wider list keeps the drafter's best guesses and the model's own
  draws: the same seed gives the same reply whatever the windows were.
- The selector also grows its candidates into a tree: the block's likeliest drafts, several of which may follow one
  token. Where the tree's first drafts promise more tokens per ms than the path, they are the window's rows: each row
  sits at its depth, reads its ancestors' keys and values and holds the bits of a window whose rows are its path. The
  window keeps the path the model's picks follow and moves its keys and values to that path's positions. A tree's
  rows draw as the model does, with or without a `seed`. `--draft-log` marks such a window with 2.
- A restored checkpoint starts the drafter's context again: its first windows after a restore draft from less.

## How a block runs

The drafter's 4-bit projections were trained over floating point rows, so their inputs are rounded to 16 bits and
multiplied as four 4-bit planes. A layer's query, key and value projections are one product: their rows are loaded one
after the other, and the three small products each waited on its few warps' reads. A layer's MLP is two parts of its
hidden rows, a card each: the second card reads the MLP's input from the first, rounds its own hidden rows by their
own largest value and sends its part of the output, which the first card adds to its own. The first card's part is the
larger one, since it starts while the input crosses. The pack holds the drafter whole; the parts are cut when it is
read. Its small BF16 projections run on the BF16 tensor cores, their weights put in the product's order when the model
is attached: a thread's four pairs of a step are one 16-byte load.

The attention of the block's rows takes a KV head's queries together, sixteen a warp, over an eighth of the window a
block, so the card reads the window's keys and values once for all sixteen rows.

The rows a window tests also feed the next block: the model's stream copies the residual after the drafter's five
layers, and another stream of the first card makes keys and values of the copies while the model goes on. A window's
keys and values of all five drafter layers are one product, so the drafter's rows of them stand on the card twice, 34
MB more. The next block's first attention waits for them. The scores of a block's candidates, each after each candidate
of the row before, are made in one launch, and the path and the tree are read from them side by side. Of a prompt's
last 2,048 rows the second card runs the drafter's product after layers 1 and 13 itself and sends one sum in place of
two residuals.

## Measured

The speeds with the drafter are in the [guide](muse_glimmer.md#measured).

Without `--seed` the drafter draws its drafts and the text differs from run to run. On an earlier build, six runs
each at temperature 1 and top-k 64: the conversation 204 tok/s (189 to 221) and the prose 154 (146 to 158).

Each pair below is of one earlier build. The tree against windows whose rows are always the drawn path, six runs each:
the conversation 177 tok/s against 160 and the prose 129 against 119; 48 replies of up to 1,200 tokens to each prompt
in one `--serve` process: 163 against 156 and 123 against 118. Drawn paths against the drafter's best guesses on a
path, before the tree: the conversation 169 against 142 (three runs each), the prose 118 against 110 (twelve replies
each); at temperature 0.6 and top-k 20, 167 against 154 and 115 against 115.