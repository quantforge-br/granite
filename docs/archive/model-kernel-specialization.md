# Archived: model kernel specialization plan

Historical plan preserved for reference. Current rules are in [CONTRIBUTING.md](../../CONTRIBUTING.md) and
[adding a model](../adding-a-model.md); open work is in [ROADMAP.md](../../ROADMAP.md).

# Plano de Evolução Arquitetural e Documental do Granite (`sm_86` / 2x RTX 3090)

Diagnóstico e detalhamento da trilha "Kernels especializados por modelo e quantização" do
[ROADMAP.md](../../ROADMAP.md), que guarda o estado de cada item.

## 1. Objetivo

Preparar o `granite` para ciclos agressivos de ultra-otimização específicos por **modelo + quantização** em 2x NVIDIA RTX 3090 (`sm_86`, TP2 sobre PCIe P2P, Ryzen 9 9950X3D, 64 GB RAM):

1. **Alinhar toda a documentação e o sistema de build** ao escopo real de manutenção (`AGENTS.md`):
   - `qwen4exp`: **Qwen4-35B-A3B GSQ-RCO IQ3_S** (experts IQ mistos + tabela n-gram `Q8_0`, base e Uncensored)
   - `mistral5`: **NemoChonk Nano 95B A7B** (experts `IQ3_XXS` em TP2 + tronco `MXFP6`, DFlash 2, `--edit`)
   - `muse_glimmer`: **Muse Glimmer 1.5 30B INT4** (denso, pesos INT4 grupos de 256, ativações INT8, KV global 4-bit, DFlash 2 com árvore, `--edit`)
   - `inkling2`: mantido como alvo legado/opcional fora do escopo ativo de manutenção.
2. **Restringir os kernels compartilhados** (`src/kernels/cuda/` e `src/prefill/`) exclusivamente a primitivas de infraestrutura agnósticas e helpers `__device__` em headers (`.cuh`).
3. **Isolar os kernels quentes (`__global__`) por modelo** em `src/models/<arch>/kernels/`, permitindo especialização estática (`constexpr`), fusões com P2P/epílogos, tuning independente de registradores/`--use_fast_math` e tempo de compilação controlado no `nvcc`.

---

## 2. Diagnóstico do Estado Atual

### 2.1. Conflito de política entre documentos

- `CONTRIBUTING.md` declarava *"Logic exists once. What two models need lives in shared code and takes each model's numbers as parameters"*.
- `AGENTS.md` determina o oposto para o escopo atual: *"Specialize inference for the exact model, weight quantization and hardware in use"* e *"Do not ... constrain a target's fast path to preserve their compatibility"*.
- Resolvido na Fase 1: `CONTRIBUTING.md` e `docs/adding-a-model.md` descrevem as duas camadas da seção 3, e `tools/check_model_layering.py` as verifica.
- Resolvido na Fase 2: os kernels de consumidor único da tabela abaixo (`mistral5`: produto MXFP e plano dos experts; `qwen4exp`: GDN, `i8_gemm`, int8-row) estão em `src/models/<arch>/kernels/`, e a biblioteca `kernels` foi dividida em `kernels_infra` e `kernels_legacy_gguf`. O estado de cada item está no [roadmap](../../ROADMAP.md).

### 2.2. Mapa real de acoplamento a kernels compartilhados

Auditoria dos `#include "granite/(kernels|prefill)/..."` e chamadas em `session.cpp`, `prompt.cpp` e `dflash2.cpp`:

| Modelo | Kernels quentes compartilhados ainda no caminho crítico | Kernels já privativos (`src/models/<arch>/kernels/`) | Diagnóstico |
| --- | --- | --- | --- |
| **`muse_glimmer`** | **Nenhum** no forward principal. Usa apenas infra (`pair_sum`, `logprobs`, `sampler`) e auxiliares de drafter (`gqa_attn`, `dense_ops`). | `products.cu` (`mma.sync m16n8k64 u4.s4/u4.u4`), `attn.cu`, `ops.cu`. | **Arquitetura de referência.** Já isolado e livre de `iq_kernels`, `native_mmvq`, `mmq`, `i8_gemm`. |
| **`mistral5`** | `native_mmvq_mx.cu` (`native_mxfp6_mmvq`, `native_mxfp8_mmvq`, `native_bf16_mmv`, usados só por `mistral5`); `expert_plan.cu` (`moe_plan`, usado só por `mistral5`); `iq_kernels.cu` (`native_gateless` como fallback não-IQ3_XXS); `router.cu`, `row_norm.cu`. | `experts.cu` (IQ3_XXS em Tensor Cores FP16), `sdsa.cu`, `streams.cu`, `ops.cu`, `vision.cu`. | Quase isolado. Falta internalizar `native_mmvq_mx` (MXFP6) e `moe_plan`, e remover `native_gateless` do caminho crítico. |
| **`qwen4exp`** | `iq_kernels.cu` (**3.671 linhas**, `native_expert_grouped`, `iq_embed_rows`, compartilhado com `inkling2`); `native_mmvq.cu` (**2.927 linhas**, `native_i8row_mmvq*`); `gdn_window.cu`, `gdn_commit.cu`, `gdn_prompt.cu` (usados só por `qwen4exp`); `src/prefill/i8_gemm.cu` (usado só por `qwen4exp`); `src/prefill/moe_mmq.cu` (compartilhado com `inkling2`); `window_gemm.cu` (DFlash 2). | `hc_read.cu`, `hc_prompt.cu`, `qsa_*.cu`, `basinkv.cu`, `dense_w8a8.cu`, `native_moe.cu`, `ple_dev.cu`, `shared_expert.cu`, etc. | **Maior gargalo de acoplamento.** O hot path MoE (GSQ-RCO IQ3_S) e projeções W8A8 ainda dependem de monolitos compartilhados. |
| **`inkling2`** | `iq_kernels.cu`, `native_mmvq.cu`, `moe_mmq.cu`, `window_gemm.cu`, `kernels_cpu`, `router.cu`, `row_norm.cu`. | `attn.cu`, `attn_prompt.cu`, `dspark.cu`, `glue.cu`, `ops.cu`, `prompt_ops.cu`. | Legado. Deve permanecer compilável sem impor restrições ou tempo de build aos 3 modelos mantidos. |

---

## 3. Nova Fronteira Arquitetural de Kernels

Substituir a regra genérica *"Logic exists once"* por uma fronteira explícita de **duas camadas**:

### Camada A - Compartilhado Permitido (`src/kernels/cuda/` + `include/granite/kernels/`)

Somente dois grupos podem viver no diretório compartilhado:

1. **Infraestrutura agnóstica a modelo e quantização (`.cu`):**
   - Comunicação TP2/P2P: `pair_sum.cu`
   - Amostragem e probabilidades: `sampler.cu`, `logprobs.cu`
   - Primitivas auxiliares frias ou de drafter DFlash 2: `elementwise.cu`, `row_norm.cu`, `gqa_attn.cu`, `dense_ops.cu` (enquanto não exigirem fusão específica por modelo)
2. **Primitivas `__device__` header-only (`.cuh` / `.hpp`, sem `__global__`):**
   - `pdl.hpp`, `peer_exchange.cuh`, `prefetch_l2.cuh`, `dp4a.hpp`, `mx_mma.cuh`, `narrow_bf16.cuh`, `bf16_bits.hpp`, `f16_bits.hpp`, `q8_1_finite.hpp`, `packed_byte.hpp`, `window_segs.hpp`, `rope_scaling.hpp`.
   - Motivo: reuso de aritmética de baixo nível sem overhead adicional em runtime, permitindo que cada modelo faça inline e especialize em seu próprio `__global__`.

### Camada B - Privativo por Modelo e Quantização (`src/models/<arch>/kernels/`)

Todo kernel no caminho crítico de **GEMV, GEMM, MoE, atenção, recorrência (GDN/DeltaProduct) e fusões com P2P/residual** pertence exclusivamente ao diretório do modelo:

- Dimensões (`n_embd`, `n_ff`, `head_dim`, `n_used`) passadas como parâmetros de template (`constexpr`) em vez de laços dinâmicos em runtime.
- Formatos de quantização restritos aos tipos reais do pack mantido, com TUs separados por família para manter cada `.cu` abaixo de 1-2 min no `nvcc`.
- Liberdade para controlar `--use_fast_math`, `__launch_bounds__`, tamanho de shared memory e estratégias de cache (`L1::no_allocate`, `L2::256B`) sem alterar bits ou performance de outra arquitetura.

---

## 4. Plano de Execução por Fases

### Fase 1 - Governança, Documentação e Guardrails Automatizados

1. **Concluir documentação de precisão e build:**
   - Criar páginas de precisão dedicadas `docs/precision/mistral5.md` e `docs/precision/muse_glimmer.md` no formato de `docs/precision/qwen4exp.md`.
   - Corrigir os comentários divergentes em `CMakeLists.txt` (linhas 1 e 79).
2. **Alinhar `CONTRIBUTING.md`, `AGENTS.md` e `docs/adding-a-model.md`:**
   - Formalizar em `CONTRIBUTING.md` a distinção entre **Camada A (infra + `.cuh`)** e **Camada B (hot kernels privativos por modelo)**.
   - Atualizar `docs/adding-a-model.md` para orientar novos modelos a seguir o padrão `muse_glimmer` (não adicionar formatos ou paths quentes em `src/kernels/cuda/`).
3. **Alinhar CMake e `tools/check_model_layering.py`:**
   - Adicionar em `cmake/models.cmake` o preset `maintained` (`qwen4exp;mistral5;muse_glimmer`) e torná-lo o default no lugar de `inkling2`; `all` continua construindo os quatro modelos.
   - Atualizar `NAMES` e `WIDTHS` em `tools/check_model_layering.py` para incluir `mistral5` e `muse_glimmer` (hoje ausentes na regex).
   - Adicionar uma checagem em `tools/check_model_layering.py` com **allowlist explícita** dos headers compartilhados permitidos para novos modelos, impedindo que `muse_glimmer`, `mistral5` (pós-Fase 2) e `qwen4exp` (pós-Fase 3) voltem a incluir `iq_kernels.hpp`, `native_mmvq.hpp` ou `moe_mmq.hpp`.

**Critério de saída da Fase 1:** `tools/check_model_layering.sh`, `tools/check_cu_includes.sh` e `python3 -m unittest discover -s serve/tests -t .` verdes; todos os arquivos em `docs/` com no máximo 300 linhas.

---

### Fase 2 - Migração de Kernels "Falso-Compartilhados" (Single-Consumer)

Mover arquivos que hoje estão em `src/kernels/cuda/` ou `src/prefill/` mas possuem **apenas um único modelo consumidor** (impacto localizado ao modelo dono, ganho imediato de isolamento):

1. **Para `src/models/mistral5/kernels/`:**
   - Mover `src/kernels/cuda/native_mmvq_mx.cu` para `src/models/mistral5/kernels/mxfp_mmvq.cu` (e seus testes de paridade para `mistral5`).
   - Mover `src/kernels/cuda/expert_plan.cu` para `src/models/mistral5/kernels/expert_plan.cu`.
   - Deixar `mx_mma.cuh` em `include/granite/kernels/` (ou mover para `mistral5` caso nenhum outro modelo use MXFP).
   - Desvincular `mistral5` de `iq_kernels.hpp` para o pack mantido (`IQ3_XXS`): remover ou isolar o fallback `native_gateless` (MXFP4) fora do caminho quente.
2. **Para `src/models/qwen4exp/kernels/`:**
   - Mover `src/kernels/cuda/gdn_window.cu` e `src/kernels/cuda/gdn_prompt.cu` para `src/models/qwen4exp/kernels/` (onde `gdn_commit.cu` já vive).
   - Mover `src/prefill/i8_gemm.cu` (e target `i8_gemm`) para `src/models/qwen4exp/kernels/i8_gemm.cu`, já que apenas `model_qwen4exp` o linka.
   - Absorver as variantes `native_i8row_mmvq*` usadas por `qwen4exp` diretamente em `src/models/qwen4exp/kernels/dense_w8a8.cu`, removendo a dependência de `native_mmvq.cu` (2.927 linhas) no hot path de decode do tronco denso.
3. **Compilação condicional de monolitos legados no CMake:**
   - Separar a biblioteca monolítica `kernels` em:
     - `kernels_infra` (`pair_sum.cu`, `sampler.cu`, `logprobs.cu`, `elementwise.cu`, `row_norm.cu`, `gqa_attn.cu`, `dense_ops.cu`): leve, linkada por todos os modelos.
     - `kernels_legacy_gguf` (`iq_kernels.cu`, `native_mmvq.cu`, `native_bf16.cu`, `nvfp4_planes.cu`, `router.cu`): compilada e linkada somente pelos modelos que ainda a consomem (`inkling2`, e temporariamente `qwen4exp` até a Fase 3).

**Critério de saída da Fase 2:** paridade bitwise preservada (`greedy_identity.py` e todos os `*_parity` da GPU); build isolado de `muse_glimmer` e `mistral5` sem compilar `iq_kernels.cu` nem `native_mmvq.cu`.

---

### Fase 3 - Especialização Individual por Modelo e Quantização

Com cada modelo dono do seu hot path, abrir frentes independentes de ultra-otimização:

#### 3.1. `qwen4exp` - Qwen4-35B-A3B GSQ-RCO IQ3_S (`n_embd=2048`, `n_ff=512`, TP2 `n_ff_half=256`)

- **Substituir `iq_kernels.cu` (`native_expert_grouped`) por kernels GSQ dedicados:**
  - Criar TUs enxutos em `src/models/qwen4exp/kernels/gsq_moe_*.cu` cobrindo exclusivamente os formatos reais do pack GSQ-RCO (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) com `K=2048` e `N_FF_HALF=256` em `constexpr`.
  - Eliminar ramificações e contagens dinâmicas de `K` em runtime (mesmo padrão observado no `inkling2`, onde IQ genérico custou 37-41 us vs 33 us especializado).
  - Avaliar descompressão de codebooks IQ direto para operandos de Tensor Core (`mma.sync` FP16 ou INT8 `dp4a`/IMMA) inspirada no `mistral5/kernels/experts.cu`.
- **Fusão de estágios no decode:**
  - Fundir `SwiGLU + quantize_q8_1` na saída do `gate/up` ou na entrada do `down` para cortar um round-trip de VRAM por camada.
  - Especializar `dense_w8a8.cu` para as larguras exatas do Qwen4 (projeções GDN e QSA) e fundir `pair_send` nos epílogos de saída.
- **Substituir `src/prefill/moe_mmq.cu` por prefill MoE dedicado ao GSQ-RCO:**
  - Desvincular `model_qwen4exp` da biblioteca compartilhada `mmq` e especializar o tiling de prefill para `n_ff_half=256` nos 6 formatos IQ do pack.
- **Embedding Q8_0 (`iq_embed_rows`):**
  - Substituir por um kernel simples de gather `Q8_0` dentro de `qwen4exp/kernels/` (junto ao `ple_dev.cu`), removendo o último símbolo importado de `iq_kernels.cu`.

#### 3.2. `mistral5` - NemoChonk Nano 95B A7B (`IQ3_XXS` experts + `MXFP6` trunk, TP2)

- **Especializar `mxfp_mmvq.cu` exclusivamente para MXFP6 (`E2M3`):**
  - Fixar dimensões conhecidas do tronco (`E=3072`, `L=768`, `F=4096`) via template, reduzindo overhead de dispatch entre MXFP8/BF16 nos lançamentos quentes do pack mantido.
  - Investigar fusão do epílogo MXFP6 com conversão para FP16 e escrita P2P (`pair_sum_half`), reduzindo a latência de sincronização entre as duas 3090.
- **Otimizar `experts.cu` (`IQ3_XXS` em Tensor Cores FP16):**
  - Especializar para `L=768` e `F/2=2048` em compile-time; perfilar ocupação de registradores na `sm_86` e testar `cp.async` / double-buffering da tabela de codebook em shared memory para janelas de 8-16 linhas (DFlash 2).
- **Reduzir custo do drafter DFlash 2 (hoje 2,2-3,0 ms vs 6,3-7,4 ms de decode):**
  - Como os anéis de atenção do drafter consomem ~1,5 ms (metade do custo do draft), avaliar especialização da atenção do drafter (`src/models/mistral5/kernels/`) em vez do `gqa_window_attn` compartilhado.

#### 3.3. `muse_glimmer` - Muse Glimmer 1.5 30B INT4 (Denso, largura `6656`, MLP `19968`, grupos 256, TP2)

- **Manter o isolamento atual e atacar os gargalos medidos (12,2 ms/linha):**
  - **MLP (`products.cu`, 7,0 ms / ~57% do tempo em 1 linha):** já opera perto do limite de banda lendo 7,2 GiB/GPU por janela; focar em eficiência para janelas de 8-16 linhas (árvore DFlash 2), ajuste de `ld.global.nc.L1::no_allocate`, prefetch L2 por grupo de 256 e fusão de `norm + int8 quantize` no epílogo.
  - **Comunicação P2P (`pair_sum_half`, 1,0 ms em 1 linha / 2,8 ms em 16 linhas):** investigar sobreposição da escrita P2P no final do `fq4_rows` (epílogo fundido com `peer_exchange.cuh`) para esconder parte dos 7 us por troca no barramento PCIe (~12 GB/s medidos).
  - **Drafter DFlash 2 (2,9 ms/bloco):** perfilar `gqa_window_attn` e `dyn_conv2` compartilhados em `dflash2.cpp`; internalizar apenas se o microbenchmark comprovar ganho líquido acima do ruído.

#### 3.4. Item a levar junto na próxima mudança destes kernels: a espera pelas palavras do ladrilho seguinte

O ptxas pode emitir as cargas do próximo ladrilho antes do primeiro uso das palavras do atual e contar as duas no mesmo
scoreboard: o warp espera a DRAM por um valor que ainda não vai ler. `behind()`, em `hy_v4_flash/kernels/prompts.cuh`, evita isso
fazendo o endereço da próxima carga depender das palavras do ladrilho anterior; os bits não mudam.

| Modelo | Kernel | Teto no prompt inteiro |
| --- | --- | ---: |
| `qwen4exp` | `gate_up_chunk_kernel` | 1,6% |
| `qwen4exp` | `down_chunk_kernel` | 0,7% |
| `nemotron_h` | `down_prompt_kernel` | 1,2 a 1,7% |

É projeção: fatia do kernel no prompt vezes as amostras nessa espera, sem a correção testada. No `hy_v4_flash` a mesma mudança
rendeu cerca de metade do teto. Não paga uma rodada própria. No `muse_glimmer`, `fq4_piece_kernel` e `iq_chunk_kernel` têm a mesma
forma no código de máquina, sem custo medido.

---

## 5. Protocolo de Validação e Critérios de Promoção

Toda mudança nas Fases 2 e 3 segue as regras de `CONTRIBUTING.md`:

| Portão | Ferramenta / Comando | Critério obrigatório |
| --- | --- | --- |
| **Isolamento e build** | `tools/check_model_layering.sh`, `tools/check_cu_includes.sh`, `nvcc --time` | Zero violações de layering; cada `.cu` novo em torno de 1-2 min isolado; build completo Release abaixo de 10 min. |
| **Paridade numérica** | `<model>_*_parity` + `compute-sanitizer` (`memcheck`, `racecheck`) | Sem erros de memória/race; invariância por posição na janela (`T=1..8/16`); erro máximo reportado contra referência CPU `double`. |
| **Qualidade** | `tools/greedy_identity.py` e/ou `tools/ppl_gate.py` | Mudanças bitwise-neutras: identidade greedy exata. Mudanças numéricas: PPL, KLD médio e top-1 comparados ao baseline, com atualização de `docs/precision/<model>.md`. |
| **Desempenho (ABBA)** | `granite-bench` em ordem A-B-B-A na mesma sessão, **270 W fixo** por RTX 3090 | Reportar `ms/window`, `passes/s`, `tok/s` (`conv`, `struct`, `prose`) e prefill (`16k`, `32k`, `128k`). Ganho em prefill não pode regredir decode. |
| **Regressão de servidor** | `python3 -m unittest discover -s serve/tests -t .` | Todos os testes verdes. |

---

## 6. Resumo das Divergências Documentais Mapeadas

| Arquivo | Divergência identificada | Status |
| --- | --- | --- |
| `README.md` | Descrevia fork de modelo único (`inkling2`) com outros modelos removidos. | **Corrigido** |
| `docs/models/index.md` | Tabela sem células de `mistral5` em 7 linhas; faltavam `GSQ-RCO`, `basinkv`, `--vision cpu` (`qwen4exp`) e `int8` (`inkling2`). | **Corrigido** |
| `docs/building.md` | Omitia `mistral5` em `Models in the build` e `gsq_pack.py` em `tools/`. | **Corrigido** |
| `docs/precision/index.md` | Omitia `mistral5` e `muse_glimmer`. | **Corrigido** |
| `docs/configuration/models.md` | Lista de `--kv` e exemplo cobriam apenas `inkling2`/`qwen4exp` incompletos. | **Corrigido** |
| `docs/configuration/gpus.md` | Escrito apenas para `inkling2`; omitia TP2 obrigatório de `mistral5`/`muse_glimmer`. | **Corrigido** |
| `docs/configuration/index.md` | Faltavam `mistral5`/`muse_glimmer` em `kv`, DFlash 2 em `spec`/`drafter`, `--expert-mode`, `--edit`, `--edit-strength` e `--vision cpu`/GPU. | **Corrigido** |
| `docs/configuration/diagnostics.md` | Faltavam referências a `muse_glimmer` em `--diag-tp-check` e `--profile`. | **Corrigido** |
| `docs/running.md` | Seção `--vision` afirmava recusar modos fora de `off | dynamic` (contradizia `--vision cpu` e modo GPU). | **Corrigido** |
| `docs/models/mistral5.md` | Não documentava visão (`--vision dynamic`) nem `reasoning_effort`. | **Corrigido** |
| `docs/model-file.md` | Introdução citava apenas Inkling 2 Mini / DSpark. | **Corrigido** |
| `CMakeLists.txt` | Comentários nas linhas 1 e 79 contradiziam `cmake/models.cmake`. | **Corrigido** |
| `CONTRIBUTING.md` | Declarava "Logic exists once", o oposto do `AGENTS.md`. | **Corrigido** |
| `docs/adding-a-model.md` | Mandava os kernels para `src/kernels/`. | **Corrigido** |
| `docs/precision/` | Sem página para `mistral5` e `muse_glimmer`. | **Corrigido** |
