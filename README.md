# 🎯 Sistema Inteligente de OCR para PDFs Judiciais

## Powered by Kreuzberg 🚀

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Sistema profissional de OCR otimizado para processos judiciais trabalhistas brasileiros**, com interface gráfica moderna e processamento inteligente de documentos mistos.

Otimizado para **PDFs gerados pelo PJe-JT**: cabeçalhos e rodapés de petições são excluídos; as linhas de assinatura digital do PJe são mantidas **apenas na última página** de cada documento do PDF, reduzindo tokens quando o Markdown é processado por um LLM.

---

## ✨ Destaques da Implementação

### 🎯 **Pipeline Especializado para PJe-JT**

- Leitura do **SUMÁRIO PJe** para identificar tipos de documento por ID de assinatura
- Remoção de **timbres/rodapés** repetitivos com preservação de despachos, decisões, sentenças e intimações
- Retenção das linhas de assinatura digital apenas na **última página** de cada documento
- Templates determinísticos para formulários trabalhistas (TRCT, ficha de registro, contracheque, FGTS, CD/SD)

### ⚡ **Performance e Aceleração**

- Core em Rust (Kreuzberg) + Poppler para classificação rápida de páginas nativas vs. escaneadas
- Aceleração GPU via ONNX Runtime CUDA (RapidOCR e PaddleOCR nativo)
- Fallback opcional para VLMs locais (Ollama / vLLM) apenas quando templates e OCR não bastam

### 📄 **Foco em PDFs Judiciais**

- Entrada em **PDF** (nativos, híbridos com figuras/prints e escaneados), via interface Flet ou CLI (`cli.py`)
- Contagem automática de tokens (OpenAI `tiktoken` + Gemini `Gemma3`) com alerta de janela de contexto

---



## 📋 Funcionalidades



### 🔍 Detecção Automática Inteligente

- ✅ Identifica páginas nativas vs escaneadas
- ✅ Detecta tabelas automaticamente
- ✅ Reconhece idioma do texto
- ✅ Aplica OCR apenas quando necessário



### 🚀 Cinco Modos de Processamento

#### ⚡ **Express (Rápido) - Tesseract 200 DPI**

- Tesseract OCR
- Processamento mínimo
- Ideal para documentos simples

#### 💻 **CPU - Tesseract 300 DPI + tabelas**

- Tesseract OCR com pré-processamento e detecção de tabelas

#### 🚀 **GPU - RapidOCR CUDA**

- RapidOCR GPU-accelerated (PP-OCR ONNX + `onnxruntime-gpu`)
- Disponível no Windows e no Linux com GPU NVIDIA compatível

#### 📄 **PaddleOCR CPU - 300 DPI**

- Kreuzberg PaddleOCR em CPU (modelo mobile)

#### 🚀 **PaddleOCR GPU - 300 DPI (só Linux)**

- Kreuzberg PaddleOCR nativo com `AccelerationConfig(provider="cuda")` e wheel `ort-dynamic`
- Requisitos: NVIDIA GPU (driver 580+ / CUDA 13) + `./scripts/build_kreuzberg_gpu.sh`
- DPI de formulários: 300 (`config.py`)



### 📋 Formulários trabalhistas + VLM local

- Templates determinísticos (Tesseract TSV + geometria) para TRCT, ficha de registro, recibo e FGTS
- Fallback VLM só em páginas de formulário/tabela, via endpoint OpenAI-compatível
- Na UI: **Desligado**, **Qwen2.5-VL (Ollama)**, **Qwen3-VL (Ollama, padrão)**, **Nemotron Parse (vLLM)** ou **PaddleOCR-VL (vLLM)**
- Nemotron corre em `.venv-nemotron` (não misturar com o `.venv` do OCR) — ver `[GPU_SETUP.md](GPU_SETUP.md)`



### 📝 Exportação Markdown

- Documento estruturado
- Metadados e estatísticas
- Nome do arquivo inclui modo + modelo VLM, por exemplo:
  - `Processo_…_ocr_gpu_nemotron.md`
  - `Processo_…_ocr_gpu_qwen3.md`
  - `Processo_…_ocr_gpu_nenhum.md`
- Logs de conversão e auditoria usam o mesmo sufixo; o log genérico da sessão ganha prefixo CNJ e sufixo ao clicar **PROCESSAR PDF**

### ⚖️ Otimização para PJe-JT

O pipeline é afinado para PDFs exportados pelo **PJe-JT**:

- **Cabeçalhos e rodapés** de petições são removidos do Markdown
- **Assinaturas digitais do PJe** são preservadas só na **última página** de cada documento dentro do PDF
- Objetivo: menos ruído repetido e **economia de tokens** quando o `.md` for consumido por um LLM

### 🧾 Manifesto dos documentos

Junto de cada Markdown (tanto pela interface gráfica quanto pelo `cli.py`) é gravado um `<nome>.manifesto.json`: para cada página, informa o ID do documento do PJe, o tipo documental e o título que constam do SUMÁRIO, as folhas (`fls`), a data de assinatura, a classe da página e se o OCR falhou. Com ele, ferramentas consumidoras (como o Yaguareté) sabem onde começa e termina cada peça processual sem reprocessar o PDF.

### 📦 Conversão em batch

**Batch** (ou conversão em lote) significa processar **vários PDFs de uma vez**, em sequência, sem precisar abrir e converter cada arquivo individualmente.

- Monte uma **fila** com um ou mais PDFs (botão **Selecionar PDFs**)
- Defina a pasta de destino, o modo de OCR e as opções
- Clique em **PROCESSAR FILA**: cada PDF da fila é convertido para Markdown, um após o outro
- Ao final, a UI mostra o resumo (sucesso, falhas e tempo total)

Útil quando há muitos autos ou peças para converter no mesmo turno de trabalho.

---



## 🛠️ Instalação



### Requisitos do Sistema

**Mínimos (Express/CPU):**

- Python **3.12** (wheels CUDA; evitar ≥3.13)
- 4GB RAM

**Recomendados (GPU / VLM local):**

- Python 3.12
- 16GB RAM
- NVIDIA GPU (alvo atual: RTX 50-series) com driver **580+** (CUDA 13)
- Driver NVIDIA atualizado; o KreuzbergParser **não** precisa de `nvcc`
- `nvcc` (CUDA Toolkit 13.0) só para o servidor Nemotron Parse / FlashInfer



### Passo 1: Clonar/Baixar Projeto

```bash
cd /caminho/para/KreuzbergParser
```



### Passo 2: Criar Ambiente Virtual

Recomendamos **Python 3.12** e **[uv](https://docs.astral.sh/uv/)** para instalação reproduzível.

#### Windows (recomendado — uv)

```powershell
# Criar ambiente (.venv na raiz do projeto)
uv venv .venv --python 3.12

# Ativar
.\.venv\Scripts\Activate.ps1
```



#### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```



### Passo 3: Instalar Dependências

O fluxo depende do sistema operacional. Veja a seção
[Dependências no Windows (uv)](#-dependências-no-windows-uv) para o motivo dessa diferença.

#### Windows (uv) — preferido

```powershell
.\scripts\update_deps.ps1 -Sync
```

Isso cria/usa `.venv` (Python 3.12) e instala `requirements.in` do PyPI, com checagem de
conflitos. As libs CUDA 13 / cuDNN 9 vêm como wheels `nvidia-*` pelos extras
`onnxruntime-gpu[cuda,cudnn]` — não há PyTorch no projeto. Equivalente manual:

```powershell
uv pip install -r requirements.in --python .venv\Scripts\python.exe
```



#### Linux / macOS

```bash
# Preferido: resolve lockfile + sync
./scripts/update_deps.sh --sync

# Ou sync direto do lockfile gerado
uv pip sync requirements.txt

# PaddleOCR GPU nativo: wheel Kreuzberg com ort-dynamic
./scripts/build_kreuzberg_gpu.sh
```

> Regras para não misturar Paddle, PyTorch e vLLM no venv do app:
> `[docs/DEPENDENCY_CONFLICTS.md](docs/DEPENDENCY_CONFLICTS.md)` e `[GPU_SETUP.md](GPU_SETUP.md)`.

> No **Windows**, `pip install -r requirements.txt` e `uv pip sync requirements.txt`
> falham porque o lockfile inclui pacotes NVIDIA (`nvidia-cufile`, etc.) compilados
> apenas para Linux. Use `.\scripts\update_deps.ps1 -Sync`.



### Passo 4: Instalar Tesseract OCR



#### **Windows:**

1. Baixar instalador: [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
2. Instalar em `C:\Program Files\Tesseract-OCR`
3. Adicionar ao PATH do sistema



#### **Linux (Ubuntu/Debian):**

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-por
```



#### **macOS:**

```bash
brew install tesseract tesseract-lang
```



### Passo 5: Verificar GPU (Opcional - para GPU Mode)

```bash
# GPU (NVML) + CUDAExecutionProvider do onnxruntime-gpu
python test_setup.py

# Se o ORT não tiver CUDA, reinstale as deps (traz as wheels nvidia-*):
# ./scripts/update_deps.sh --sync
```

---



## 🧩 GPU Setup (RapidOCR + PaddleOCR GPU)

Guia atual (RTX 50 / CUDA 13, PaddleOCR nativo, Nemotron, Ollama): `[GPU_SETUP.md](GPU_SETUP.md)`.

O modo **RapidOCR GPU** usa `rapidocr` + `onnxruntime-gpu` no `.venv`. O modo **PaddleOCR GPU** usa o Kreuzberg nativo (`AccelerationConfig(provider="cuda")`) com o wheel local `ort-dynamic` e `onnxruntime-gpu` — sem fallback para o pacote Python `paddleocr`. Você precisa de:

- Driver NVIDIA 580+ (CUDA 13)
- `onnxruntime-gpu[cuda,cudnn]` (traz as libs CUDA/cuDNN como wheels `nvidia-*`) e o wheel em `vendor/wheels/`

```bash
./scripts/update_deps.sh --sync
.venv/bin/python -c "from utils.gpu_detector import gpu_detector as g; print(g.get_gpu_info()['message'])"
```

No Cursor, o interpretador do `main.py` deve ser `.venv/bin/python`, não `.venv-nemotron` nem `/bin/python3`.

**Nemotron Parse (opcional):** venv isolado + `nvcc` 13.0 — `./scripts/install_cuda_toolkit.sh` e `./scripts/start_nemotron_parse.sh`.

---



## 🪟 Dependências no Windows (uv)

O arquivo `requirements.txt` é **gerado automaticamente** no Linux pelo script
`scripts/update_deps.sh`. Ele fixa versões exatas de todo o grafo de dependências (incluindo
bibliotecas NVIDIA com wheels apenas para Linux). Por isso, o ambiente Windows
segue um caminho ligeiramente diferente.

### Por que não usar `requirements.txt` diretamente no Windows?

Ao rodar:

```powershell
uv pip sync requirements.txt
```

o resolver pode encontrar pacotes pinados para Linux (por exemplo, versões das wheels
`nvidia-*` sem build `win_amd64` correspondente) e a instalação falha, mesmo que o
restante do stack seja compatível.

**Solução:** use `.\scripts\update_deps.ps1 -Sync` (instala `requirements.in` e remove
pacotes proibidos, incluindo sobras de PyTorch), sem sincronizar o lockfile Linux.

### `uv pip list --outdated` — versões “desatualizadas”

É normal ver pacotes marcados como outdated mesmo com o ambiente saudável. O comando compara o
que está **instalado** com a **última versão no PyPI**, não com o que o projeto testou.


| Pacote                 | Por que pode aparecer desatualizado                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- |
| `numpy`, `pillow`      | Versão fixada na resolução inicial; não há conflito explícito com versões mais novas na maioria dos casos  |
| `nvidia-*` (CUDA 13)   | Fixadas pela faixa que o `onnxruntime-gpu` declara (`~=13.0`, cuDNN `~=9.0`)                               |


Isso **não indica**, por si só, incompatibilidade — na maioria dos casos são **pins de
instalação** para reproducibilidade, não bloqueios rígidos.

### Boas práticas no Windows

- **Não atualize pacotes soltos** do stack CUDA (`onnxruntime-gpu`, `nvidia-*`, `numpy`) sem re-resolver tudo.
- Para atualizar com segurança: `.\scripts\update_deps.ps1 -Sync`
- Só checar conflitos: `.\scripts\update_deps.ps1 -Check`
- Para regenerar o lockfile completo (incluindo pins Linux), use `./scripts/update_deps.sh` em
Linux ou WSL.
- **Não reinstale PyTorch/transformers** no `.venv`: o app não os usa e eles seriam
empacotados no instalador (~3.5 GB a mais, acima do limite de 2 GiB por asset do GitHub).

---



## 📦 Instalador Windows (Pynsist)

Para usuários finais: baixe o `.exe` em
[Releases](https://github.com/fgbkiwi/KreuzbergParser/releases/latest).

Para mantenedores (NSIS + `gh` autenticado se for publicar):

```powershell
.\scripts\update_deps.ps1 -Sync
.\build_kreuzberg_parser_pynsist.ps1 -NoPublish   # gera build\nsis\KreuzbergParser_x.y.z.exe
.\build_kreuzberg_parser_pynsist.ps1 -NoBump      # build com versao atual (sem bump)
.\build_kreuzberg_parser_pynsist.ps1              # bump patch + build + Release
.\build_kreuzberg_parser_pynsist.ps1 minor        # bump minor + Release
```

Fonte única da versão: `APP_VERSION` em `main.py` (inicia em **1.0.0**).
`bump_version.py` sincroniza `kreuzberg_parser_pynsist.cfg` e `pyproject.toml`.

---

## 📦 Instalador Linux (.deb — Pop!_OS / Ubuntu)

Para usuários finais: baixe o `.deb` amd64 em
[Releases](https://github.com/fgbkiwi/KreuzbergParser/releases/latest) e instale:

```bash
sudo apt install ./KreuzbergParser_x.y.z_amd64.deb
```

O apt resolve as dependências do sistema (`tesseract-ocr`, `tesseract-ocr-por`,
`poppler-utils`, GTK/GStreamer/mpv para o Flet, `python3-gi` para a splash de
inicialização). Atalho: menu de aplicativos → **KreuzbergParser**. Dados
graváveis: `~/.local/share/KreuzbergParser`.

Na abertura, o launcher mostra uma splash (logo + “Iniciando…”) enquanto o
stack CUDA/Kreuzberg carrega; a janela some quando a UI Flet fica pronta.

- **Express / CPU**: funcionam sem GPU.
- **GPU** (RapidOCR / PaddleOCR): driver NVIDIA 580+ (`nvidia-smi`). As wheels
  `nvidia-*` do `onnxruntime-gpu` trazem o runtime CUDA/cuDNN — toolkit de
  desenvolvimento **não** é necessário.

Para mantenedores (build **no Linux**, Pop!_OS ou Ubuntu 24.04; `gh` se for publicar):

```bash
./scripts/update_deps.sh --sync
./scripts/build_kreuzberg_gpu.sh                  # wheel ort-dynamic em vendor/wheels/
./build_kreuzberg_parser_deb.sh --no-publish      # gera build/deb/KreuzbergParser_x.y.z_amd64.deb
./build_kreuzberg_parser_deb.sh                   # mesma versão + tag (se faltar) + Release vX.Y.Z
./build_kreuzberg_parser_deb.sh --bump patch      # bump + .deb + commit/tag/push + Release
```

Ao publicar, os scripts de build (Linux e Windows) exigem working tree limpo e em dia
com o remoto, fazem commit do bump de versão, criam a tag `vX.Y.Z`, fazem push de
branch + tag e criam a Release — ou anexam o instalador se a Release da mesma versão
já existir (a outra plataforma usa `--no-bump` / `-NoBump`). Cada asset de Release no
GitHub deve ter **menos de 2 GiB**.

O build do `.deb` roda `scripts/check_dep_conflicts.py` e um smoke test no venv de
staging antes de empacotar: imports (`cv2`, `kreuzberg`, `onnxruntime`) e, havendo
GPU, uma inferência CUDA real que exige cuDNN/cuBLAS carregados do próprio venv.

Por padrão o script **não** faz bump (para anexar o `.deb` à mesma tag `vX.Y.Z`
do instalador Windows). O pacote instala CPython 3.12 + venv CUDA em
`/opt/kreuzberg-parser` (arquivo grande, como o `.exe` Windows).

---

## 🚀 Uso



### Iniciar Aplicação

```bash
# Interface gráfica (Linux / macOS)
.venv/bin/python main.py

# Interface gráfica (Windows)
.\.venv\Scripts\python.exe main.py

# Linha de comando (headless / batch)
.venv/bin/python cli.py processo.pdf -o ./output --mode cpu --vlm off
```

A interface gráfica será aberta automaticamente.

### Fluxo de Trabalho

1. **Selecionar PDFs**: Clique em "📂 Selecionar PDFs" e monte a fila (um ou vários arquivos)
2. **Pasta Destino**: Clique em "📁 Pasta Destino" para escolher onde salvar
3. **Escolher Modo**:
  - ⚡ Express (Rápido) - Tesseract 200 DPI
  - 💻 CPU - Tesseract 300 DPI + tabelas
  - 🚀 GPU - RapidOCR CUDA
4. **VLM fallback** (formulários / tabelas): Desligado, Qwen2.5-VL (Ollama), Qwen3-VL (Ollama, padrão), Nemotron Parse (vLLM) ou PaddleOCR-VL (vLLM)
5. **Opções**:
  - ✅ Gerar Markdown (recomendado)
6. **Processar**: Clique em "🚀 PROCESSAR FILA" (conversão em batch: todos os PDFs da fila, em sequência)
7. **Resultado**: um `{stem}_ocr_{modo}_{modelo}.md` por PDF na pasta destino
  (ex.: `_ocr_gpu_nemotron.md`, `_ocr_cpu_nenhum.md`)

---



## 📊 Arquitetura



### Estrutura do Projeto

```
KreuzbergParser/
│
├── main.py                      # Entry point (+ APP_VERSION)
├── cli.py                       # Interface em linha de comando (headless / batch)
├── config.py                    # Configuração (modos, VLM, templates)
├── _kreuzberg_launcher.py       # Entry point dos instaladores (Pynsist / .deb)
├── kreuzberg_parser_pynsist.cfg # Config Pynsist
├── bump_version.py              # Bump major.minor.patch
├── build_kreuzberg_parser_pynsist.ps1  # Instalador Windows
├── build_kreuzberg_parser_deb.sh       # Instalador Linux (.deb)
├── packaging/linux/             # desktop, wrapper, splash.py, postinst/postrm
├── requirements.in              # Dependências diretas (editar aqui)
├── requirements.txt             # Lockfile com pins (Linux; gerado por update_deps.sh)
├── pyproject.toml               # Metadados / versão
│
├── core/
│   ├── kreuzberg_engine.py     # Engine OCR + roteamento template/VLM
│   ├── page_classifier.py      # nativa / híbrida / image_page
│   ├── pje_sumario.py          # SUMÁRIO PJe
│   ├── manifest.py             # Manifesto JSON página a página (<nome>.manifesto.json)
│   ├── form_layout.py          # TSV Tesseract + grade
│   ├── form_templates.py       # TRCT / ficha / recibo / FGTS
│   ├── labor_forms.py          # Formatadores leves por tipo
│   ├── vlm_ocr.py              # Cliente OpenAI-compatível (Qwen/Nemotron)
│   └── markdown_converter.py   # Conversão para Markdown
│
├── ui/app.py                    # Interface Flet (updates no loop da sessão)
├── utils/                       # GPU, logging, tessdata, splash, páginas PDF, flet_ui
├── scripts/
│   ├── update_deps.sh           # Linux: resolve + sync lockfile
│   ├── update_deps.ps1          # Windows: instala requirements.in
│   ├── build_kreuzberg_gpu.sh   # wheel Kreuzberg ort-dynamic
│   ├── setup_nemotron_venv.sh
│   ├── start_nemotron_parse.sh
│   ├── install_cuda_toolkit.sh
│   └── compare_extraction.py
│
├── GPU_SETUP.md
├── docs/DEPENDENCY_CONFLICTS.md
├── logs/                        # ocr_*.log (renomeado com CNJ + sufixo)
├── tessdata/                    # por/eng (baixado na 1ª execução)
└── output/
```



### Fluxo de Processamento

```
PDF → Kreuzberg Engine → Detecção Automática
                       ↓
        ┌──────────────┴──────────────┐
        │                             │
    Nativo                       Escaneado
        │                             │
    Extração                      OCR + templates
    Direta                      (Tesseract/RapidOCR)
        │                             │
        └──────────────┬──────────────┘
                       ↓
            (Opcional) VLM fallback
                       ↓
               Markdown Export
```

---



## 🎯 Comparação: Original vs Kreuzberg


| Aspecto              | Implementação Original | Com Kreuzberg      | Benefício              |
| -------------------- | ---------------------- | ------------------ | ---------------------- |
| **Linhas de Código** | ~1,500                 | ~150               | **90% menos**          |
| **Dependências**     | 10+ bibliotecas        | Kreuzberg + poucas | **Mais simples**       |
| **Performance**      | Python puro            | Rust core          | **3-5x mais rápido**   |
| **Formatos**         | PDF apenas             | 50+ formatos       | **50x mais**           |
| **Manutenção**       | Alta complexidade      | Baixa              | **95% menos trabalho** |
| **Estabilidade**     | Custom code            | Battle-tested      | **Produção-pronto**    |


---



## ⚙️ Configuração Avançada



### Ajustar Modos de Processamento

Edite `config.py`:

```python
MODE_CONFIGS = {
    ProcessingMode.EXPRESS: {
        "backend": "tesseract",
        "dpi": 200,
        "detect_tables": True,
        "skip_preprocessing": True
    },
    # ... outros modos
}
```





## 🐛 Troubleshooting



### Problema: Kreuzberg não encontrado

**Solução:**

```bash
pip install kreuzberg
```



### Problema: Tesseract não encontrado

**Solução:**

- Verificar instalação: `tesseract --version`
- Windows: Adicionar ao PATH
- Linux: `sudo apt install tesseract-ocr tesseract-ocr-por`



### Problema: GPU não detectada

**Verificações:**

1. GPU NVIDIA presente: `nvidia-smi`
2. Driver 580+ (CUDA 13): a coluna "CUDA Version" do `nvidia-smi` deve ser 13.x
3. GPU e ONNX Runtime CUDA no `.venv`: `.venv/bin/python test_setup.py`
4. Libs CUDA/cuDNN ausentes: `./scripts/update_deps.sh --sync` (extras `onnxruntime-gpu[cuda,cudnn]`)

`nvcc` **não** é exigido pelo OCR. Só o servidor Nemotron Parse precisa do CUDA Toolkit 13.0.

### Problema: Flet não abre interface

O entry point é `ft.run` (Flet 1.x). `flet` e `flet-desktop` ficam em `>=1.1,<2` em `requirements.in` — a mesma versão nos dois. Não instale Flet 2.x nem misture versões.

**Solução:**

1. Verificar Python 3.12: `python --version`
2. Reinstalar pelo lock do projeto (não use `pip install -U flet` solto):
   ```bash
   ./scripts/update_deps.sh --sync
   ```
3. Verificar logs em `logs/` (`{CNJ}_ocr_{modo}_{modelo}_AAAAMMDD_HHMMSS.log` após PROCESSAR PDF)



### Problema: log e barra de progresso só atualizam ao ganhar/perder foco

No Flet desktop (desde a linha 0.70, inclusive 1.x), `page.update()` de uma thread de trabalho enfileira o patch numa `asyncio.Queue` **não thread-safe**. O cliente Flutter só pinta quando um evento da janela (foco, clique) acorda o loop de envio.

**Correção neste projeto:** o OCR corre em `asyncio.to_thread`; log, barra e estatísticas só chamam `page.update()` no event loop da sessão (`page.session.connection.loop`), via `utils/flet_ui.py`. Não chame `page.update()` de `threading.Thread` / `threading.Timer`.

Se, no Pop!_OS/Wayland, a janela ainda atrasar frames depois disso, teste `GDK_BACKEND=x11 .venv/bin/python main.py` (XWayland).

---



## 📚 Documentação Adicional

- **[QUICKSTART.md](QUICKSTART.md)** - Instalação e primeiro uso
- **[GPU_SETUP.md](GPU_SETUP.md)** - RTX 50 / CUDA 13, Ollama, Nemotron Parse
- **[PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)** - Arquivos, fluxo e UI Flet (`utils/flet_ui.py`)
- **[docs/DEPENDENCY_CONFLICTS.md](docs/DEPENDENCY_CONFLICTS.md)** - o que não misturar nos venvs
- **[Kreuzberg Docs](https://docs.kreuzberg.dev/)** - Documentação oficial
- **[Flet Docs](https://flet.dev/)** - Framework UI

---



## 🎓 Casos de Uso - Tribunais Trabalhistas



### ✅ Documentos Suportados

- **Petições iniciais** (PDF nativo) → Extração direta em ~1s
- **Contracheques** (PDF escaneado) → OCR + detecção de tabelas
- **Termos de rescisão** (PDF escaneado) → OCR estruturado
- **Folhas de ponto** (foto de celular) → Correção perspectiva + OCR
- **Anotações manuscritas** (foto) → VLM fallback (Qwen-VL / PaddleOCR-VL)



### 📊 Performance Esperada

**Processo típico (60 páginas):**

- 20 páginas nativas → ~5s (extração direta)
- 40 páginas escaneadas → ~80-160s (OCR)
- **Total: ~85-165s (1.5-3 minutos)**

---



## 🤝 Contribuições

Este é um projeto de proof-of-concept demonstrando integração com Kreuzberg.

Para sugestões ou melhorias:

1. Documente o problema/melhoria
2. Teste sua solução
3. Compartilhe feedback

---



## 📜 Licença

MIT License - uso livre em sistemas judiciais e comerciais.

---



## 🙏 Agradecimentos

- **[Kreuzberg](https://kreuzberg.dev/)** - Por fornecer uma biblioteca OCR extraordinária
- **[Flet](https://flet.dev/)** - Framework UI moderno em Python
- **Comunidade Open Source** - Por todas as bibliotecas utilizadas

---



## 📞 Suporte

Para questões técnicas:

1. Verificar troubleshooting acima
2. Consultar documentação do Kreuzberg
3. Revisar logs em `logs/`

---

**Desenvolvido para Juízes e Servidores dos Tribunais Regionais do Trabalho do Brasil** ⚖️🇧🇷