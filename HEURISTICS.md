# Heurísticas de aplicação de OCR

Este documento descreve **quando** o pipeline chama OCR. A decisão é por página física do PDF (não pelo número `Fls.`). O texto nativo vem do Poppler (`pdftotext`). A geometria das imagens embutidas vem de `pdfimages -list`, com posição opcional via `pdftohtml -xml`.

Três classes saem de `classify_page` (`core/page_classifier.py`):

| Classe | OCR |
|---|---|
| `native` | Não. O Markdown usa o texto residual do `pdftotext`. |
| `hybrid` | Só nas figuras de conteúdo que passam nos filtros da seção 6. O corpo da página continua nativo. |
| `image_page` | Sempre, sobre o raster da página inteira. Passes extras nas seções 7 e 8. |

`KreuzbergOCREngine.process_pdf` só entra no OCR de página inteira quando `page_class == "image_page"`. Páginas `native` e `hybrid` seguem outro caminho. O corte de timbre (`core/letterhead.py`) roda **depois** da classificação e não muda a classe nem dispara OCR.

---

## 1. Texto que entra na decisão

Antes de medir a página, `strip_pje_boilerplate` remove o carimbo eletrônico: `Fls.`, assinatura PJe (`Documento assinado eletronicamente por …`), assinatura digital, bloco Unico (signatário, data, reason, location, código, página), URL de validação do PJe, número do documento, número do processo e linha Serpro. O que sobra é o **residual**.

O id de assinatura do carimbo **novo** (`Documento assinado… - XXXXXXX`) liga a página a uma linha do SUMÁRIO. O carimbo **antigo** (`Assinado eletronicamente por: … - id`) não entra na classificação de OCR; só marca intimação e ato judicial para o corte de timbre.

### 1.1 Residual só de carimbo (`residual_is_overlay_only`)

Verdadeiro quando o residual, depois do strip, tem menos de `RESIDUAL_NATIVE_CHARS` (padrão **200**) **ou** o que resta, depois de descartar linhas com `date:`, `reason:`, `location:`, `este material foi criado` ou `página `, continua abaixo desse piso.

### 1.2 Residual utilizável (`residual_text_is_usable`)

Verdadeiro só se **todas** as condições abaixo valem. O piso de caracteres é o mesmo `RESIDUAL_NATIVE_CHARS` (200).

1. Não é só carimbo (seção 1.1).
2. Há pelo menos **20** palavras de 4 ou mais letras (latino, com acentos).
3. Letras / caracteres não brancos ≥ **0,45**.
4. No máximo **20** caracteres de controle (código &lt; 32, fora de quebra de linha e tab).
5. E uma das duas:
   - o texto contém um indício de português jurídico (`parágrafo`, `cláusula`, `empregado`, `empresa`, `trabalho`, `convenção`, `contrato`, `artigo`, `salário`, `hora`, `sindicato`, `fgts`, `clt`, `rescisão`, `petição`, `contestação`, `réplica`, `intimação`, `despacho`, `audiência`, `testemunha`, `número`, `registro`, com e sem acento); **ou**
   - há pelo menos **40** palavras de 4 ou mais letras.

Um residual longo que falha nesses testes é tratado como camada quebrada (sopa de encoding ou contorno vetorial), não como texto nativo. Além disso, quando a página tem scan de página inteira, `embedded_ocr_is_corrupted` invalida camadas de OCR antigas corrompidas (explosão de espaços `>= 12 000` chars com `>= 78%` de espaços, sopa de tokens de 1–2 caracteres, ou densidade de ruído `>= 3%`), roteando a página para `image_page`.

### 1.3 Residual limpo sobre scan esparso

`residual_has_clean_content` olha o residual depois de tirar assinatura eletrônica, URLs, linhas de número do processo/documento e `ID. … - Pág. N`:

- pelo menos **12** caracteres alfanuméricos (o piso sobe no scan esparso; ver abaixo);
- alfanuméricos / não brancos ≥ **0,70**;
- caracteres “estranhos” (fora de letra, dígito, espaço e `./\-–—ºª°,;:()[]'`) ≤ **12%** do texto;
- existe uma palavra de 3+ letras **ou** uma sequência de 5+ dígitos.

`residual_covers_sparse_scan` é verdadeiro quando **toda** figura de conteúdo é um scan esparso (seção 2.4) **e** o residual limpo tem alfanuméricos suficientes para o tamanho comprimido da maior figura:

```text
mínimo = max(12, (maior_tamanho_comprimido − 1024) // 120)
```

Um cabeçalho curto e limpo (`PODER JUDICIÁRIO…`) não cobre um scan maior: o OCR da página inteira continua.

---

## 2. O que conta como figura

`pdfimages` ignora `smask`, `mask` e `stencil`. Sem `pdfimages`, a lista de imagens fica vazia: página só com carimbo vira `image_page`; texto utilizável sem figura vira `native`; figuras reais deixam de promover a página a `hybrid`.

Constantes em pixels da imagem embutida (não em pontos PDF), salvo onde se usa a caixa de exibição:

| Nome | Valor | Papel |
|---|---|---|
| `A4_SCAN_MIN_WIDTH` / `A4_SCAN_MIN_HEIGHT` | 1500 × 2000 | Scan de página inteira |
| `BLANK_PAGE_MAX_BYTES` | 1024 | Fluxo CCITT de página vazia |
| `SPARSE_SCAN_MAX_BYTES` | 8192 | Scan bitonal com poucas linhas |
| `LOGO_MAX_SIDE` / `LOGO_MAX_AREA` | 120 px / 25 000 px² | Ícone ou logo |
| lado máximo de carimbo quadrado | 150 × 150 | Também é logo |
| `MEDIUM_FIGURE_MIN_AREA` / `MEDIUM_FIGURE_MIN_HEIGHT` | 40 000 px² / 200 px | Figura de conteúdo |
| `PRINT_MIN_HEIGHT` / `PRINT_MIN_ASPECT` | 900 px / 1,6 (altura/largura) | Print alto de celular |
| `GOVBR_STRIP_MIN_WIDTH` / `GOVBR_STRIP_MAX_HEIGHT` | 600 / 220 | Faixa horizontal (gov.br) |
| `LETTERHEAD_MIN` implícito no teste sem posição | largura ≥ 1200, altura ≤ 400, largura &gt; 2,5× altura | Timbre quando não há coordenada |
| `LETTERHEAD_TOP_RATIO` | 0,18 | Topo da página |
| `BANNER_MAX_HEIGHT_RATIO` | 0,22 | Altura máxima de banner |
| `FOOTER_BOTTOM_RATIO` | 0,15 | Rodapé (a base da imagem fica nos últimos 15%) |
| faixa de uma linha de texto | largura ≥ 600, altura 1–48, largura &gt; 8× altura | Não é figura de conteúdo |

### 2.1 Logo ou ícone

Maior lado ≤ 120 **e** área ≤ 25 000, **ou** largura e altura ≤ 150, **ou** tamanho de exibição estimado via `x-ppi`/`y-ppi` (`largura*72/x_ppi`, `altura*72/y_ppi`) com maior lado ≤ **105 pt** e área ≤ **8 500 pt²**. Além disso, `mark_repeated_images` marca imagens não-A4 repetidas em **≥ 3** páginas (`object_id` ou assinatura `(w, h, bytes, enc, bpc)`) como `is_repeated_chrome`, excluindo-as de `is_content_figure`.

### 2.2 Banner de cabeçalho ou rodapé

Não faz parte de pilha `gov.br` (`in_govbr_stack`, ativada apenas quando há ≥ 3 faixas horizontais em página `overlay_only`).

- **Cabeçalho**, se há posição: o topo (`y / altura da página`) ≤ 0,18, a altura de exibição ≤ 22% da página, e a imagem é larga (largura de exibição ≥ 45% da página, ou largura &gt; 2× altura).
- **Cabeçalho**, sem posição: o teste intrínseco de timbre (largura ≥ 1200, altura ≤ 400, largura &gt; 2,5× altura).
- **Rodapé**: a base da imagem fica em ≥ 85% da altura da página e a altura de exibição ≤ 18% da página.

Banner, rodapé e imagens repetidas (`is_repeated_chrome`) **não** são figura de conteúdo. Faixa em pilha `gov.br` **é**.

### 2.3 Figura de conteúdo (`is_content_figure`)

A imagem é figura de conteúdo se não for repetida (`is_repeated_chrome`) nem logo e valer, nesta ordem:

1. está em pilha `gov.br` (`in_govbr_stack`); ou
2. não é banner/rodapé, e é scan de página inteira (largura ≥ 1500 **e** altura ≥ 2000); ou
3. área ≥ 40 000 **e** altura ≥ 200; ou
4. altura ≥ 900 **e** altura/largura ≥ 1,6 (print de tela).

Na classificação, a figura ainda é descartada se for página em branco (2.4) ou faixa de uma linha de texto (largura ≥ 600, 0 &lt; altura ≤ 48, largura &gt; 8× altura). Várias faixas de linha sobre texto utilizável **não** tornam a página híbrida.

### 2.4 Scan bitonal vazio ou esparso

Os dois exigem 1 bit por canal e tamanho de scan de página inteira.

- **Vazio:** tamanho comprimido conhecido e ≤ 1024 bytes. Some da lista de figuras de conteúdo.
- **Esparso:** tamanho comprimido &gt; 1024 e ≤ 8192 bytes. Continua figura de conteúdo, mas pode cancelar o OCR se o residual já cobre o conteúdo (seção 1.3). Acima de 8192 bytes o scan é denso: a página vai para OCR mesmo com residual limpo curto.

---

## 3. Árvore de classificação

`classify_page` avalia os testes nesta ordem. O primeiro que casar define a classe.

1. **`force_image_ocr` e residual não utilizável** → `image_page`.  
   O SUMÁRIO pediu OCR (seção 4), e o `pdftotext` não entregou texto utilizável.

2. **Residual só de carimbo, existe scan bitonal vazio e não há outra figura de conteúdo** → `native`.  
   Carimbo sobre CCITT vazio. OCR e VLM não rodam.

3. **`residual_covers_sparse_scan`** → `native`.  
   Todo o conteúdo visual é scan esparso e o texto nativo já traz o mesmo conteúdo (por exemplo um número AIRR). OCR da GPU só repetiria o `pdftotext`.

4. **Residual só de carimbo** → `image_page`.  
   Cobre scan, foto ou formulário sem camada de texto (inclusive página sem imagem nenhuma: subtipo `vector_outline`). Um carimbo mais uma foto **não** vira híbrida: híbrida exige texto utilizável.

5. **Residual utilizável** → `native` se todas as figuras forem scans de página inteira e o residual tiver ≥ 400 caracteres e ≥ 50 palavras; senão `hybrid` se houver figura de conteúdo; senão `native`.

As posições de `pdftohtml -xml` são carregadas seletivamente (`load_pdf_layouts_for_pages`) apenas para as páginas candidatas a `hybrid` (ou sob demanda em `image_page` com ≥ 2 fotos).

6. **Residual com ≥ 200 caracteres, não utilizável, e sem scan de página inteira** → `image_page` se houver figura de conteúdo; senão `native`.  
   Sopa de encoding sem raster de página inteira permanece nativa. Com figura, a página inteira vai para OCR (não o caminho híbrido).

7. **Caso restante** → `image_page` se houver figura de conteúdo; senão `native`.  
   Na prática, o caso que sobra com figura é residual não utilizável **com** scan de página inteira.

Texto utilizável mais figura de conteúdo é sempre `hybrid`. O argumento `is_petition_like` é aceito e ignorado.

Se o SUMÁRIO marcou `force_image_ocr` mas o residual é utilizável, a página **não** vira `image_page`. O motor conta isso como `force_ocr_skipped`. A flag continua gravada na classificação (ela ainda liga tabelas e templates **se** a página for `image_page` por outro motivo).

---

## 4. Quando o SUMÁRIO pede OCR (`force_image_ocr`)

`classify_pdf_pages` casa o id de assinatura da página com o SUMÁRIO (`core/pje_sumario.py`). Vários ids na mesma página: prefere entrada de formulário forçado; senão uma entrada que não seja genérica nem petição; senão uma que não seja genérica; senão a primeira.

`is_force_image_form` é verdadeiro se o tipo **ou** o título, em minúsculas, contém uma destas chaves:

- termo de rescisão de contrato de trabalho, `trct`
- comunicação de dispensa e seguro desemprego, `cd/sd`
- ficha de registro de empregado, ficha de registro
- contracheque/recibo de salário, contracheque/recibo, contracheque, recibo de salário
- extrato de fgts
- documento de identificação
- carteira de trabalho e previdência social, `ctps`
- convenção coletiva, convencao coletiva, trabalho (cct), `(cct)`
- acordo coletivo, trabalho (act), `(act)`

Entrada genérica (`despacho`, `intimação`, `certidão`, `ata da audiência`, `documento diverso`, `solicitação de habilitação`) **zera** o force e o tipo, salvo se ela mesma for formulário forçado. `documento diverso` é sempre genérico. Petição, contestação, réplica e manifestação não forçam OCR; com texto utilizável e figura a página segue a regra híbrida normal.

O force **não** basta. A seção 3, passo 1, só promove a página a `image_page` quando o residual não é utilizável. CCT/ACT com texto português bom permanece `native` ou `hybrid`.

---

## 5. Página nativa

`_process_native_page` não chama OCR. O corpo é o residual (formatado se o tipo do documento for reconhecido). Biblioteca registrada: `poppler.pdftotext`.

---

## 6. Página híbrida: OCR por figura

`_process_hybrid_page` parte do residual e só chama OCR numa figura que sobrevive a todos os filtros abaixo. Ordem real:

1. **Todas as figuras de conteúdo já estão no texto nativo** (`_figures_already_in_native_text`): não extrai e não faz OCR. Exige layout (`pdftohtml`). Cada figura ou é faixa de uma linha (altura de exibição &gt; 0 e ≤ **28** pt, e o residual tem ≥ **200** caracteres) ou tem caixa válida coberta por texto nativo (item 5). Sem layout, sem coordenada `y`, ou com largura/altura de exibição ≤ 0, o atalho não vale e a extração segue.

2. Extração com `skip_logos=True` (`extract_page_images_to_dir`). O arquivo nem chega ao OCR se:
   - o índice no nome é máscara/stencil (não há imagem de conteúdo nessa posição do fluxo);
   - o arquivo tem **&lt; 2048** bytes;
   - a metadado diz logo, banner/rodapé, ou não é figura de conteúdo;
   - não há metadado e o arquivo parece logo (mesmo teste de 120 px / 25 000 px² ou 150×150; se o Pillow falhar, arquivo **&lt; 4000** bytes conta como logo).

3. No laço de OCR, ainda são pulados:
   - arquivo **&lt; 3000** bytes;
   - logo, banner ou rodapé;
   - sem metadado e aparência de logo (o mesmo teste do item 2).

4. **Retângulo coberto pelo texto nativo** (`native_text_covers_rect`): soma-se o texto dos blocos cujo centro cai dentro da figura. Com **≥ 40** caracteres, o OCR daquela figura não roda.

5. **Faixa da altura de uma linha sobre texto nativo** (`_figure_is_native_text_line`): altura de exibição &gt; 0 e ≤ **28**, e o residual já tem ≥ **200** caracteres.

6. O OCR da figura roda com `prefer_tables=True` (no Tesseract, PSM 6).

7. **Depois** do OCR, o resultado é descartado (a chamada já aconteceu) quando o texto é utilizável no sentido da seção 9 **e** repete o residual (`is_duplicate_figure_text`):
   - o OCR normalizado tem ≥ **24** caracteres e está contido no texto nativo; ou
   - `SequenceMatcher` ≥ **0,72**; ou
   - ≥ **82%** das palavras do OCR com mais de 2 caracteres aparecem no texto nativo.

Texto de figura não utilizável não entra no Markdown como OCR. Se a descrição por VLM estiver ligada, a figura pode receber uma legenda. Isso não é uma segunda chamada de OCR.

---

## 7. Página imagem: OCR da página inteira

Toda `image_page` é rasterizada e passa por `_ocr_png_bytes`. Não há um segundo teste de “vale a pena”. O DPI do raster depende do subtipo e do tipo de documento (print de chat, formulário, ou o DPI do modo), mas a chamada de OCR acontece nos três casos.

`Kreuzberg.ExtractionConfig.force_ocr` vai **True** nessa chamada, porque a entrada já é uma imagem. O `force_ocr: False` de `MODE_CONFIGS` não decide página; só entra se alguém chamar o extrator sem forçar.

Passes adicionais, todos condicionais:

### 7.1 Segundo OCR da página com Tesseract (tabelas)

Roda quando **todas** valem:

- o tipo está em `FORM_KINDS` (`trct`, `cd_sd`, `ficha_registro`, `recibo`, `fgts`, `cnh`, `identidade`, `ctps`);
- o primeiro OCR não devolveu tabela em Markdown;
- o backend do modo **não** é Tesseract;
- a extração por template está **desligada**.

### 7.2 OCR de caixas de palavra (template)

`try_structured_extraction` / `extract_with_template` chama o Tesseract TSV (`ocr_words`) quando a página já é `image_page`, os templates estão ligados (padrão) e o tipo resolvido está em `TEMPLATE_KINDS` (o mesmo conjunto de `FORM_KINDS`).

- A flag `force_image_ocr` também abre esse caminho, mas um tipo fora do conjunto (CCT, ACT, ou tipo desconhecido com texto que não casa com formulário) devolve `unknown_kind` **sem** chamar `ocr_words`.
- A detecção de `identidade` (`looks_like_identidade_text` / `refine_kind`) exige documento curto (`≤ 1 500` chars no texto / `≤ 1 800` chars no refine) e ausência de marcadores de prosa jurídica (procuração, ata, estatuto, CEDO). Campos KV genéricos validam formato de CPF/RG/data e há trava de retenção (`retention_guard`, mínimo 30% do texto em páginas &gt; 1 200 chars), que também bloqueia fallback VLM de página inteira para `identidade`.
- Primeiro passe: PSM **6**.
- PSM **11** só se o primeiro não atinge o preenchimento mínimo: `fill_ratio ≥ TEMPLATE_MIN_FILL_RATIO` (**0,45**) e Markdown não vazio.
- Se o template preenche, o corpo da página passa a ser o Markdown do template. O OCR da página inteira já ocorreu antes.

### 7.3 OCR por figura quando o OCR da página não serve

Se a descrição de imagem está ligada, o corpo (já formatado) **não** é utilizável (seção 9) e a página não foi preenchida por template nem pelo VLM de formulário, e a extração acha **duas ou mais** figuras de conteúdo (mesmos cortes de logo, banner e arquivo &lt; 3000 bytes):

- cada figura recebe OCR (`prefer_tables=True`);
- texto utilizável entra no bloco da figura;
- texto não utilizável segue para legenda VLM, sem novo OCR.

Com zero ou uma figura de conteúdo, não há esse OCR por figura. A página pode receber uma única legenda VLM do raster, de novo sem novo OCR — exceto páginas `vector_outline` com apenas carimbo/folio do PJe (`_is_blank_pje_stamp_page`), que pulam o VLM.

### 7.4 Re-OCR em grade para pranchas/jornais densos

No modo `paddle_gpu`, se uma `image_page` (fora de `FORM_KINDS`) tiver raster muito amplo (`max(w, h) ≥ 4200` ou `w × h ≥ 13 MP`) ou texto OCR muito denso (`≥ 15 000` chars), o motor refaz o OCR em grade sobreposta (2×2 em ordem por coluna) para preservar leitura de colunas e texto miúdo.

---

## 8. Tipos que mudam o OCR já decidido

Estes itens **não** escolhem a classe. Só mudam opções da chamada que a seção 3 ou 6 já autorizou.

| Condição | Efeito |
|---|---|
| `doc_kind in FORM_KINDS` ou `force_image_ocr` na `image_page` | `prefer_tables=True` no OCR da página (Tesseract em PSM 6; Paddle com detecção de tabela) |
| subtipo `print_chat` | raster em `dpi_screenshot` (220 no GPU/CPU/Paddle, 200 no Express) |
| tipo em `FORM_KINDS` ou `cnh` | raster em `dpi_form` (300; 250 no Express) |
| demais `image_page` | raster no `dpi` do modo (300; 200 no Express) |
| OOM de CUDA no PaddleOCR | a mesma imagem é refeita na CPU |
| modo GPU (RapidOCR) e erro de RapidOCR/ONNX | o motor passa para CPU/Tesseract e refaz a página |

O tipo usado nesses testes vem primeiro do SUMÁRIO (`tipo_to_kind`). Palavras-chave no texto (`detect_doc_kind_from_text` / `refine_kind`) refinam o tipo **depois** do OCR da página, então disparam o segundo passe Tesseract e o template, não a classificação inicial. Exceção: o force da seção 4 já foi resolvido antes, a partir do tipo do SUMÁRIO.

---

## 9. Texto de OCR “utilizável”

`_ocr_text_is_usable` não decide se o OCR roda. Decide se o resultado segura a página ou a figura, em vez de cair na legenda VLM (e, na híbrida, se o resultado pode ser comparado ao texto nativo para descarte).

Sobre o texto do OCR:

1. tira o carimbo com `strip_pje_boilerplate`;
2. tira `PJe`, `Fls.` / `Fls.: N` e o bloco `Documento assinado…`;
3. conta caracteres alfanuméricos.

Utilizável se essa contagem ≥ `IMAGE_OCR_MIN_CHARS` (**40**). `Fls.`, `PJe` e a linha de assinatura sozinhos não bastam.

A legenda VLM (`ENABLE_IMAGE_DESCRIPTION`, fallback VLM ligado, modelo que descreve imagem) só entra quando esse teste falha. Gráficos 1-bit pequenos/logos/faixas passam por filtro visual pré-VLM, e o prompt instrui o VLM a responder `[IGNORAR]` para logotipos, brasões, QR codes, assinaturas isoladas ou carimbos sem valor probatório (cacheados em `_vlm_describe_cache`). Não substitui a decisão de chamar OCR.

---

## 10. Parâmetros que não decidem mais

Permanecem na API ou no `Config` e **não** entram na escolha:

| Parâmetro | Situação |
|---|---|
| `RESIDUAL_HYBRID_CHARS` (120) | Argumento ignorado. Híbrida exige residual utilizável (piso de 200) mais figura de conteúdo. |
| `FULL_PAGE_IMAGE_COVERAGE` (0,40) e `MEDIUM_FIGURE_COVERAGE` (0,08) | Ignorados. A geometria em pixels substituiu a cobertura em relação à área A4. |
| `MIN_NATIVE_PAGE_CHARS` (80) | Limiar anterior ao classificador. |
| `is_petition_like` | Ignorado em `classify_page`. |
| `MODE_CONFIGS[*].force_ocr` | Sempre `False`. Não escolhe página. A chamada sobre raster passa `force_ocr=True` ao Kreuzberg. |
| corte de timbre (`LETTERHEAD_REPEAT_MIN_PAGES` = 3) | Não reclassifica. Páginas `image_page` e páginas com `force_image_ocr` ficam fora do corte. |

---

## Onde está no código

| Decisão | Arquivo |
|---|---|
| Classes, geometria, residual, scan vazio/esparso | `core/page_classifier.py` (`classify_page`, `residual_text_is_usable`, `residual_covers_sparse_scan`) |
| Tipos do SUMÁRIO que pedem OCR | `core/pje_sumario.py` (`FORCE_IMAGE_OCR_TIPOS`, `resolve_entry_for_page`) |
| Despacho native / hybrid / image e passes extras | `core/kreuzberg_engine.py` |
| Figura já coberta pelo texto; OCR repetido | `core/page_layout.py` (`native_text_covers_rect`, `is_duplicate_figure_text`) |
| Tesseract TSV do template (PSM 6 e 11) | `core/form_templates.py`, `core/form_layout.py` |
| Pisos numéricos de configuração | `config.py` (`RESIDUAL_NATIVE_CHARS`, `IMAGE_OCR_MIN_CHARS`, `TEMPLATE_MIN_FILL_RATIO`) |
