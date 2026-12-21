# Roadmap

Itens planejados para os modelos do escopo de manutenção ([AGENTS.md](AGENTS.md)): `qwen4exp` (GSQ-RCO IQ3_S),
`mistral5` (NemoChonk Nano 95B A7B) e `muse_glimmer` (Muse Glimmer 1.5 30B INT4), em 2x RTX 3090 TP2.

## BasinKV em todos os modelos suportados

Objetivo: `--kv basinkv` em todos os modelos mantidos, como implementação CUDA nativa do Granite de
[BasinKV](https://github.com/zellige-ai/basinkv). Cada GPU mantém um prefixo do KV residente e o resto do histórico em
RAM pinned. As páginas que a atenção precisa são buscadas por PCIe antes da atenção, sem paginação em disco e sem
extensão Python.

| Modelo | KV que cresce com o contexto | `--kv` hoje | BasinKV |
| --- | --- | --- | --- |
| `qwen4exp` | 10 camadas de sparse attention (QSA, seleção top-k nativa); as 30 Gated DeltaNet têm estado fixo | `int8` (default), `basinkv` | Feito: `src/models/qwen4exp/kernels/basinkv.cu`, [guia](docs/models/qwen4exp.md#sparse-kv-offload) |
| `mistral5` | camadas de sparse MQA com indexer top-k (`sdsa_attend`, `idx_topk`); as DeltaProduct têm estado fixo | `fp8` (default), `int8` | Pendente |
| `muse_glimmer` | 13 camadas globais densas, sem rotary, KV 4-bit em grupos de 32; as 39 sliding (janela de 2.048, FP16) ficam no anel | fixo, rejeita `--kv` | Pendente |

### `mistral5`

- Mesmo desenho do `qwen4exp`: prefixo residente, sufixo em RAM pinned, bancos CLOCK por sessão e card, páginas
  escolhidas pela seleção do indexer. As linhas `fp8`/`int8`, as escalas, a seleção e a ordem da atenção não mudam,
  então a saída deve ser bit a bit a mesma de `--kv fp8`/`int8` com o mesmo pack.
- O índice do indexer, os estados DeltaProduct e os anéis do drafter DFlash 2 ficam no device.
- Invalidar o slot de qualquer página de sufixo reescrita: rejeição especulativa, checkpoint restaurado, prompt relido.
- Respeitar a divisão TP2 atual (atenção no primeiro card, MLP e experts nos dois) e as duas formas de
  `--expert-mode` (`tp`, `peer`).

### `muse_glimmer`

- Sem indexer nativo: as camadas globais leem todas as posições, então escolher páginas exige um scorer de blocos
  (Quest ou `SphereIndex` do BasinKV) no device. Isso torna a atenção global aproximada.
- Pré-condição: o guia declara uma única forma de cache (a treinada) e nenhum flag com perda. Um modo com perda precisa
  da aprovação do operador antes da implementação, e precisa ser opt-in.
- O histórico em RAM guarda as células 4-bit treinadas como estão, sem requantizar para INT8 ou WHT-INT4. As camadas
  sliding continuam no anel FP16 do device.
- As camadas globais não têm posições próprias, então o peso de raio parcial-RoPE (`alpha`) do Quest não se aplica:
  calibrar o scorer para cabeças só NoPE.
- Respeitar o layout TP2 por estágio: cada card guarda a própria cabeça de cada camada e a cabeça do outro card nas
  camadas do seu estágio.

### Aceite (por modelo)

- Paridade: `mistral5` bit a bit contra o `--kv` default. `muse_glimmer` via `granite-bench --quality`
  teacher-forced contra a referência exata, mais recuperação de agulhas/RULER em 262.144, 524.288 e 1.048.576 tokens.
- Medidas em 2x RTX 3090, ABBA contra o `--kv` default: VRAM de pico por card, RAM pinned, prefill e decode por
  profundidade de contexto e aceitação do drafter.
- Orçamento de RAM: o histórico pinned cabe nos 64 GB do host junto com o que o modelo já põe em RAM (linhas n-gram
  do `qwen4exp`, experts). Se não couber, a criação da sessão falha com o motivo.
- Docs no mesmo change: guia do modelo (seção de memória), linha `--kv` de `docs/models/index.md` e
  `docs/configuration/index.md`, `docs/configuration/models.md` e o help da CLI.
- Infraestrutura comum (alocação pinned, mapa de páginas, bancos CLOCK) só vai para `src/` se dois modelos usarem a
  mesma forma. Os kernels quentes ficam em `src/models/<arch>/kernels/` ([plano](docs/plans/model-kernel-specialization.md)).

## Kernels especializados por modelo e quantização

Objetivo: cada modelo mantido dono do seu caminho quente, para otimizar por modelo + quantização sem mudar bits ou
desempenho de outra arquitetura. Diagnóstico completo e mapa de acoplamento em
[docs/plans/model-kernel-specialization.md](docs/plans/model-kernel-specialization.md).

Fronteira de duas camadas:

- **Camada A, compartilhada** (`src/kernels/cuda/`, `include/granite/kernels/`): infraestrutura agnóstica a modelo e
  quantização (`pair_sum`, `sampler`, `logprobs`; `elementwise`, `row_norm`, `gqa_attn`, `dense_ops` enquanto não
  pedirem fusão por modelo) e primitivas `__device__` header-only sem `__global__` (`pdl.hpp`, `peer_exchange.cuh`,
  `prefetch_l2.cuh`, `dp4a.hpp`, `mx_mma.cuh`, `narrow_bf16.cuh`, `bf16_bits.hpp`, `f16_bits.hpp`,
  `q8_1_finite.hpp`, `packed_byte.hpp`, `window_segs.hpp`, `rope_scaling.hpp`).
- **Camada B, privativa** (`src/models/<arch>/kernels/`): todo GEMV, GEMM, MoE, atenção, recorrência (GDN,
  DeltaProduct) e fusão com P2P ou residual. Dimensões como parâmetros de template (`constexpr`), só os formatos do
  pack mantido, um TU por família de formato, e `--use_fast_math`, `__launch_bounds__`, shared memory e hints de
  cache escolhidos por modelo. `muse_glimmer` já segue esse padrão e é a referência.

### Fase 1: governança, docs e guardrails

- [x] Docs alinhadas ao escopo mantido: `README.md`, `docs/models/index.md`, `docs/building.md`,
  `docs/configuration/*`, `docs/running.md`, `docs/models/mistral5.md`, `docs/model-file.md`,
  `docs/precision/index.md`.
- [x] `docs/precision/mistral5.md` e `docs/precision/muse_glimmer.md` no formato de `docs/precision/qwen4exp.md`.
- [x] `CONTRIBUTING.md`: trocar "Logic exists once" pela fronteira Camada A / Camada B, alinhada ao `AGENTS.md`.
- [x] `docs/adding-a-model.md`: novos modelos seguem o padrão `muse_glimmer`, sem formatos ou caminhos quentes em
  `src/kernels/cuda/`.
- [x] `CMakeLists.txt`: comentários da linha 1 e do `include(cmake/models.cmake)` alinhados ao default real
  (`maintained`).
- [x] `cmake/models.cmake`: preset `maintained` (`qwen4exp;mistral5;muse_glimmer`) como default; `all` continua
  construindo os quatro modelos.
- [x] `tools/check_model_layering.py`: incluir `mistral5` e `muse_glimmer` em `NAMES` e `WIDTHS`, e uma allowlist
  dos headers compartilhados que impeça `muse_glimmer`, `mistral5` (após a Fase 2) e `qwen4exp` (após a Fase 3) de
  voltar a incluir `iq_kernels.hpp`, `native_mmvq.hpp` ou `moe_mmq.hpp`. `SHARED_KERNEL_HEADERS` é a Camada A;
  `OTHER_KERNEL_HEADERS` lista o que `mistral5` e `qwen4exp` ainda incluem fora dela e só pode encolher.

Saída: `tools/check_model_layering.sh`, `tools/check_cu_includes.sh` e
`python3 -m unittest discover -s serve/tests -t .` verdes; nenhum arquivo em `docs/` acima de 300 linhas.

### Fase 2: kernels falso-compartilhados (um único consumidor)

- [x] `mistral5`: o produto MXFP8/MXFP6/BF16 está em `src/models/mistral5/kernels/mxfp_mmvq.cu` e o plano dos experts
  em `src/models/mistral5/kernels/expert_plan.cu`, declarados em `granite/models/mistral5/kernels.hpp` e cobertos por
  `mistral5_kernels_parity`. `mx_mma.cuh` fica compartilhado como primitiva de dispositivo.
- [x] `mistral5`: o fallback MXFP4 (`native_gateless`, `iq_kernels.hpp`) saiu da sessão. O carregamento recusa um pack
  cujos experts roteados não sejam `IQ3_XXS`.
- [x] `mistral5`: o include morto de `bf16_gemv.hpp` foi removido. `router_select` tem mais de um consumidor
  (`inkling2`, `qwen4exp`, `mistral5`) e fica na Camada A (`router.hpp` em `SHARED_KERNEL_HEADERS`).
- [x] `qwen4exp`: `gdn_window.cu` e `gdn_prompt.cu` estão em `src/models/qwen4exp/kernels/`, com seus headers em
  `granite/models/qwen4exp/kernels/` e o teste `qwen4exp_gdn_prompt_parity`. O commit simples (`gdn_commit_layers`)
  foi unido ao `gdn_commit.cu` do modelo; não há mais cópia em `src/kernels/cuda/`.
- [x] `qwen4exp`: `i8_gemm.cu`, seus headers (`i8_gemm.hpp`, `i8_rows.cuh`) e seu teste (`qwen4exp_i8_gemm_test`) estão
  em `src/models/qwen4exp/kernels/`; o target `i8_gemm` foi absorvido por `qwen4exp_kernels`, sem fast math.
- [x] `qwen4exp`: as variantes `native_i8row_mmvq*` saíram de `native_mmvq.cu` para
  `src/models/qwen4exp/kernels/dense_i8row.cu` (`i8row_*`, `dense_i8row.hpp`, teste `qwen4exp_i8row_parity`). Ficam ao
  lado de `dense_w8a8.cu`, e não dentro dele, porque compilam com `--use_fast_math`. O despacho compartilhado
  `native_mmvq` não aceita mais o tipo int8-row. O quantizador `q8_1` das ativações continua compartilhado até a Fase 3.
- [x] CMake: a biblioteca `kernels` virou `kernels_infra` (`pair_sum`, `sampler`, `logprobs`, `elementwise`,
  `row_norm`, `gqa_attn`, `dense_ops`, `router`), linkada por todos, e `kernels_legacy_gguf` (`iq_kernels`,
  `native_mmvq`, `native_bf16`, `nvfp4_planes`, `expert_halves`), que só existe quando `inkling2` ou `qwen4exp` está
  no build e é linkada só por eles (`qwen4exp` até a Fase 3). Os testes dos kernels legados seguem a mesma condição.

Saída: paridade bit a bit preservada (`tools/greedy_identity.py` e todos os `*_parity` na GPU); os builds de
`muse_glimmer` e `mistral5` não compilam mais `iq_kernels.cu` nem `native_mmvq.cu`; `OTHER_KERNEL_HEADERS` sem entrada
para `mistral5` e sem os headers `gdn_*` e `i8_gemm.hpp` em `qwen4exp`.

### Fase 3: especialização por modelo

`qwen4exp` (GSQ-RCO IQ3_S, `n_embd=2048`, `n_ff=512`, `n_ff_half=256` em TP2):

- [x] Os experts roteados da janela rodam em `src/models/qwen4exp/kernels/gsq_moe_*.cu`, só com os formatos do pack
  (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`), `K=2048` e `n_ff` 256 ou 512 em `constexpr`, com os
  mesmos bits de `native_expert_grouped` (teste `qwen4exp_gsq_moe_parity`). O modelo recusa packs com experts NVFP4
  ou Q4_0. Operandos de Tensor Core no gate/up (`mma.sync` INT8, `IQ3_XXS`): rejeitado. Só ganha com quatro ou mais
  entradas por expert (1,11x com quatro, 1,58x com oito) e perde com uma ou duas (0,67x e 0,84x), que são cerca
  de 80% dos grupos de uma janela de oito linhas.
- [x] Fundir `SwiGLU + quantize_q8_1` na saída do gate/up ou na entrada do down: não vale o custo. O kernel do
  SwiGLU é 1,7% do tempo de GPU da janela, abaixo do ruído de medição do passo, e a mesma fusão já perdeu no
  `inkling2`.
- [x] Projeções densas da janela (`dense_i8row.cu`, ao lado de `dense_w8a8.cu`): `i8row_tile_kernel` já é compilado
  para as duas larguras (`K=2048` e `K=256`). As três projeções no caminho crítico rodam entre 56% e 74% do limite
  de memória e somam 12% do tempo de GPU do decode; no limite das três o passo ganharia cerca de 4%, abaixo do
  ruído de medição. `pair_send` é 0,8% do tempo de GPU: fundi-lo nos epílogos não foi implementado.
- [x] Os experts roteados do prompt rodam em `src/models/qwen4exp/kernels/gsq_prompt*.cu`, sem a biblioteca `mmq`
  (que fica para o `inkling2`): os seis formatos do pack, um só tile de 128 x 128, cada linha arredondada uma vez e
  copiada para seus pares, pesos, ativações e codebook copiados para a shared memory um passo à frente (`cp.async`),
  quatro tiles de linhas por bloco no down e a saída escrita em colunas inteiras. Mesmos bits do `mul_mat_q` nos
  seis formatos e mesmo texto greedy em uma e duas placas (teste `qwen4exp_gsq_prompt_parity`). Por produto, 1,21x a
  1,30x no gate/up e 1,27x a 1,35x no down; o prefill ganha 1,08x em 16k, 1,08x em 32k e 1,07x em 128k (1,12x em
  uma placa), com o decode dentro do ruído. Em chunks de até 300 linhas os produtos empatam com a biblioteca (0,93x
  a 1,05x). O gate/up roda a 50% do limite de memória e o down a 52%. Rejeitados: tiles menores na biblioteca (1% a
  5% mais lento) e 16 warps por bloco (4% a 5% mais lento).
- [x] O gather `Q8_0` do embedding é do modelo: `embed_rows` em `src/models/qwen4exp/kernels/window_inputs.cu`, com os
  mesmos bits de `iq_embed_rows` (teste `qwen4exp_ple_parity`).

`mistral5` (experts `IQ3_XXS`, tronco `MXFP6`, TP2):

- [x] `mxfp_mmvq.cu`: o produto MXFP6 (`E2M3`) tem kernels com o comprimento da linha em template para as três
  larguras do tronco (`E=3072`, `F/2=2048`, `L=768`); o formato já era parâmetro de template, então não há dispatch
  MXFP8/BF16 dentro do kernel. Mesmos bits. No kernel isolado, 1,13x em `[3072][2048]` com 8 colunas e 1,28x em
  `[3072][768]` com 16; as demais formas não mudam, e o passo inteiro fica dentro do ruído. Fundir o epílogo com a
  conversão FP16 e a escrita P2P (`pair_sum_half`): não implementado. A troca é limitada pelo enlace, e no limite
  dele o passo ganharia menos de 5%, abaixo do ruído de medição.
- [x] `experts.cu`: `L=768` e `F/2=2048` já eram constantes de template. O perfil mostra um kernel limitado pelo que
  executa, não pela memória: com os pesos no cache L2 uma janela cai só de 104 para 87 µs, e a decodificação é
  limitada pelas leituras em shared memory com índice aleatório. A cópia do bloco de linhas por `cp.async` rende
  1,05x a 1,07x no kernel com os mesmos bits, e 1,01x a 1,015x no decode junto com o produto do tronco. Rejeitados:
  `cp.async` na tabela de codebook (0,89x), tabela de máscaras de sinal (0,77x), tabela em dois planos de 32 bits
  (0,97x) e menos colunas de grupos no grid (sem ganho). Índices sem conflito de banco renderiam no máximo 1,11x,
  o que pede outro layout de pack.
- [x] Drafter DFlash 2: a atenção sobre os anéis fica no `gqa_window_attn` compartilhado. Ela é 5,6% do tempo de GPU
  do decode (cerca de um quarto do passe do drafter), e mesmo no limite de memória das duas formas de anel o passo
  ganharia menos de 5%, abaixo do ruído de medição.

`muse_glimmer` (denso, largura 6.656, MLP 19.968, grupos de 256, TP2):

- [x] MLP (`products.cu`): `fq4_rows` é 59% do tempo de GPU do decode e já lê os pesos com
  `ld.global.nc.L1::no_allocate`, com um kernel por tamanho de janela. Em janelas de 16 linhas o produto de entrada
  do MLP roda a 87% do limite de memória da placa e os demais entre 75% e 80%: só menos bytes mudam isso. Pedir os
  pesos alguns grupos à frente e ler os operandos do próximo tile antes dos MMAs deixaram os produtos grandes mais
  lentos. `norm + int8 quantize` não cabe no epílogo do produto em TP2, porque a soma das duas placas vem antes da
  norma; a troca e a norma em um só lançamento já perdeu (0,99x).
- [x] P2P (`pair_sum_half`): a escrita P2P de dentro do kernel do produto não foi refeita. Stores de 2 bytes
  espalhados pelo enlace travam o kernel que os emite (0,95x na tentativa anterior), a troca de uma janela de 16
  linhas roda a 72% do limite do enlace, e nesse limite o passo ganharia menos de 5%.
- [x] Drafter DFlash 2: ficam os kernels compartilhados. No decode, `gqa_window_attn` é 1,3% do tempo de GPU da
  primeira placa e `dyn_conv2` 0,3%, abaixo do ruído de medição do passo.

### Portões de promoção (Fases 2 e 3)

| Portão | Ferramenta | Critério |
| --- | --- | --- |
| Isolamento e build | `tools/check_model_layering.sh`, `tools/check_cu_includes.sh`, `nvcc --time` | Zero violações; nenhum `.cu` novo acima de 2 min isolado; build Release completo abaixo de 10 min. |
| Paridade numérica | `<model>_*_parity`, `compute-sanitizer` (`memcheck`, `racecheck`) | Zero erros; invariância por posição na janela (`T=1..8/16`); erro máximo contra a referência CPU `double`. |
| Qualidade | `tools/greedy_identity.py`, `tools/ppl_gate.py` | Mudança bit-neutra: 100% de identidade greedy. Mudança numérica: PPL, KLD médio e top-1 contra o baseline, e `docs/precision/<model>.md` atualizado. |
| Desempenho | `granite-bench` em ABBA na mesma sessão, 270 W por RTX 3090 | `ms/window`, `passes/s`, `tok/s` (`conv`, `struct`, `prose`) e prefill em 16k, 32k e 128k. Ganho de prefill não pode regredir o decode. |
| Servidor | `python3 -m unittest discover -s serve/tests -t .` | Verde. |
