# AI_LOG.md — Registo de uso de assistente de IA

**Projeto:** P2 — Tema A2: segmentação de pólipos em colonoscopia com modelos fundacionais (Kvasir-SEG)
**Grupo:** `DL_P2_TP1-G1`
**Assistente:** Claude (Anthropic)

---

**Membro:** Eliana Monteiro — **Papel no grupo:** A1

## PL06 — Divisões treino/validação/teste com 3 seeds

**Ponto de partida (protocolo):** divisão 80/10/10 (800/100/100), seeds 1, 2 e 3, ficheiros `splits_seed*.json`, hash registado no `PROTOCOLO.md`, CVC-ClinicDB fora das divisões.

**Pedido à IA:** função para gerar as divisões e, correr no Google Colab com os dados no Drive.

- A IA propôs a função `criar_splits`: permutação com `numpy.random.default_rng(seed)`, 800/100/100, JSON com **nomes** de ficheiros (não caminhos), hash SHA-256 de cada JSON e asserts de ausência de sobreposição.
- **Erro da própria IA, detetado ao reescrever o código para o passo a passo:** a primeira versão não criava a pasta de saída (`mkdir`), pelo que daria erro se a pasta não existisse; também não verificava que imagens e máscaras tinham os mesmos nomes. Corrigido antes de a versão final ser corrida (a função corrida no Colab já tem as duas verificações).
- **Resultado real (Colab, caminho `MyDrive/P2 - APA/Kvasir-SEG`):**
  - seed 1: 800/100/100, sha256 `2e59908720aa…`
  - seed 2: 800/100/100, sha256 `8e54099dd6ab…`
  - seed 3: 800/100/100, sha256 `52feb9d9f8c5…`
- **Verificado:** a célula foi corrida **duas vezes** e os três hashes foram idênticos nas duas execuções (divisão reprodutível); os `assert` de 1000 imagens, nomes iguais entre imagens e máscaras e ausência de sobreposição treino/validação/teste passaram sem erro.
- **Ainda por verificar:** (a) que os conjuntos de teste das 3 seeds são diferentes entre si; (b) comparar os hashes copiados para o `PROTOCOLO.md` com o output do Colab, já que foram transcritos a partir de uma captura de ecrã. A verificação dos dados (antes pendente) está feita, na secção seguinte.
- Ficheiros: `splits_seed1.json`, `splits_seed2.json`, `splits_seed3.json` (em `MyDrive/P2 - APA/splits`; a seguir para `data/` no repositório), função `criar_splits` (a passar de célula do Colab para `src/dados.py`).

---

## PL06 — Verificação dos dados (semana 4 do protocolo)

**Ponto de partida (protocolo):** contar 1000 pares, abrir 10 máscaras e confirmar valores 0/255, registar as resoluções.

**Pedido à IA:** código para o Colab com três células: contagem de pares e resoluções, valores de 10 máscaras e visualização de pares imagem–máscara.

- A IA propôs as três células e **avisou de antemão** que as máscaras, sendo `.jpg`, provavelmente não teriam só dois valores (dúvida declarada pela IA, porque não tinha visto os dados).
- **Resultado real (Colab):**
  - 1000 imagens e 1000 máscaras; 0 pares com tamanhos diferentes.
  - Largura 332–1920, altura 352–1072; **333 resoluções distintas** (a mais frequente, 622×530, em 78 imagens).
  - 10 máscaras (seed 0): mín 0, máx 255, 13 a 16 valores distintos, 100% dos píxeis perto de 0/255; área do pólipo entre 1,2% e 50,7%.
  - Inspeção visual de 4 pares: máscaras alinhadas com os pólipos.
- **Achados relevantes para o projeto:**
  1. As máscaras **não são binárias puras** (artefactos de JPEG): ficou definida a regra `máscara = píxel > 127` para todo o grupo.
  2. Com 333 resoluções diferentes, redimensionar para 352×352 deforma as imagens; a métrica tem de ser calculada na resolução original (redimensiona-se a previsão).
  3. Na amostra de 10, só 1 pólipo tem área < 2% (subgrupo "pequeno"); amostra demasiado pequena para concluir, fica para a A5 medir em todas as máscaras.
- **Verificado por quem correu:** os outputs acima foram colados do Colab e comparados com o protocolo (resoluções de 332×487 a 1920×1072; 1000 pares).
- **Limitação:** a verificação de valores usou só 10 máscaras; a contagem e as dimensões cobrem as 1000.
- Ficheiros: `resolucoes.csv` (`MyDrive/P2 - APA`; a copiar para o repositório).

---

## PL06 — Data augmentation (proposta, ainda não verificada)

**Pedido à IA:** definir e justificar a data augmentation (tarefa 4 de A1; a execução é da A2).

- A IA propôs flips, rotação, recorte/escala e brilho/contraste ligeiros, com justificação clínica, e um exemplo em `albumentations`. Os valores (30° de rotação, 0,2 de brilho/contraste, escala 0,7–1,0) são pontos de partida da IA, **não vêm do protocolo**.
- **Erro da IA corrigido na mesma conversa:** a IA tinha dito que a augmentation se aplica "à baseline e ao SAM afinado". Segundo o protocolo, a A4 pré-calcula os embeddings do encoder uma única vez, pelo que a augmentation só se aplica à U-Net (a não ser que se pré-calculem embeddings de versões aumentadas).
- **Por verificar (A2):** desenhar 5 imagens aumentadas com a máscara por cima e confirmar que a máscara continua a cobrir o pólipo; confirmar a lista final e os valores com a validação; confirmar com A4 que a afinação não usa augmentation.

---

## Repositório — estrutura no GitHub

**Ponto de partida (protocolo, secção 2.3):** estrutura `README.md`, `AI_LOG.md`, `PROTOCOLO.md`, `configs/`, `data/`, `src/`, `notebooks/`, `runs/`, `app/`, `paper/`, `requirements.txt`.

**Pedido à IA:** ajuda para criar a estrutura no GitHub, a partir de capturas de ecrã do guia, do `.gitignore` e do repositório.

- A IA listou o que faltava, explicou como criar pastas no site do GitHub (o nome do ficheiro com `/` cria a pasta), analisou o `.gitignore` (`data/*` com as exceções `!data/splits_seed*.json` e `!data/resolucoes.csv` funciona como pretendido) e forneceu `requirements.txt` e conteúdo inicial para os ficheiros.
- **Problemas nas respostas da IA:**
  1. As primeiras respostas davam comandos de terminal (`mkdir`, `touch`), mas o repositório é gerido só pelo site do GitHub.
  2. Sobre o `.gitignore`, a IA acrescentou muitas sugestões opcionais (incluindo `git rm --cached`) que não eram precisas e causaram confusão; o `.gitignore` já estava correto.
  3. Propôs `.gitkeep` para as pastas vazias; foi substituído por um `README.md` com uma linha em `configs/`, `notebooks/` e `paper/`.
  4. Disse que eram "6 pastas e não 7", mas a lista da aluna tinha 7 entradas (`src/`, `data/`, `configs/`, `runs/`, `notebooks/`, `app/`, `paper/`) e a própria tabela da IA listava 7. Erro de contagem, sem consequência.
  5. Chegou a sugerir `paper/resultados.csv` e subpastas de `paper/` como obrigatórios para já; ficam para quando houver resultados.
- **Verificado:** a captura da página principal do repositório foi comparada com a estrutura da secção 2.3: `app`, `configs`, `data`, `notebooks`, `paper`, `src`, `.gitignore`, `AI_LOG.md`, `PROTOCOLO.md`, `README.md` e `requirements.txt` estão presentes. `runs/` não aparece, como esperado (está no `.gitignore`).
- **Por verificar:** repositório privado com o nome `DL_P2_TP1-G1`; docentes adicionados como colaboradores (Settings → Collaborators).

---

## README do projeto

**Ponto de partida (guia PL06, secção 2.5):** pedir um `README.md` à IA, comparar com a análise do problema e registar o que a IA inventou.

**Pedido à IA:** README para o tema A, com base no PDF do protocolo.

- A IA organizou o README (problema, dados, métodos, avaliação, estrutura, papéis, estado das vias, calendário, referências, licenças). O conteúdo factual (datasets, divisão 80/10/10, métrica, hipóteses, datas) vem do protocolo.
- **O que a IA acrescentou e não vem do protocolo (a verificar):**
  1. Os títulos completos das referências (Jha 2020, Bernal 2015, U-Net, SAM, SAM 2, MedSAM, PraNet, Metrics Reloaded), escritos de memória.
  2. A afirmação de que o SAM e o SAM 2 têm licenças da Meta que devem ser verificadas antes de uso fora do contexto académico.
  3. A tabela "Estado das vias", com o estado inicial escolhido pela IA.
- **Por verificar:** títulos e anos das referências nos artigos originais; licenças do SAM e do SAM 2 nos repositórios oficiais; nomes dos elementos e papéis (deixados como `<nome>`).

---

## Resumo de erros da IA e pendentes (A1)

| # | Onde | Erro / Incidente | Como foi detetado | Correção |
|---|---|---|---|---|
| 1 | `criar_splits` (v1) | Sem criação da pasta de saída; sem verificação de nomes imagem/máscara | Revisão do código ao escrever o passo a passo | `mkdir` e `assert imgs == masks` adicionados antes de correr no Colab |
| 2 | README | Passos de execução que referem código inexistente | Revisão do rascunho | Marcados "por implementar"; atualizar à medida que o código existir |
| 3 | Data augmentation | A IA afirmou que a augmentation se aplicava também ao SAM afinado, o que contradiz os embeddings pré-calculados do protocolo | Releitura do protocolo (papel A4 e plano da semana 8) ao preparar a tarefa | Corrigido: aplica-se só à U-Net; a confirmar com A2 e A4 |
| 4 | Verificação dos dados | Expectativa de máscaras 0/255 puras não se confirmou (13–16 níveis por JPEG) | Output da célula 2 | Regra única `> 127` registada no `PROTOCOLO.md` e a comunicar a A2, A3 e A5 |
| 5 | Estrutura do GitHub | Comandos de terminal quando só se usa o site do GitHub; sugestões opcionais no `.gitignore` que confundiram | Ao tentar aplicar os passos | Instruções refeitas para o site do GitHub; `.gitignore` mantido como estava |
| 6 | Estrutura do GitHub | Contagem errada ("6 pastas" quando eram 7) | Releitura da lista e da tabela da IA | Sem consequência; mantidas as 7 entradas |
| 7 | README | Títulos das referências escritos de memória; afirmação sobre licenças do SAM não presente no protocolo | Comparação do README com o PDF do protocolo | A confirmar nos artigos e repositórios oficiais |


*Secção A1 gerada com apoio de IA a partir do histórico desta conversa; os valores numéricos (800/100/100, hashes, resoluções e valores das máscaras) correspondem aos outputs reais obtidos pela aluna no Google Colab.*


---

**Membro:** Sara Costa — **Papel no grupo:**  A3 

> Este registo segue a tabela da secção 8 do protocolo (proposta da IA → funcionou? → o que estava
> errado ou em falta → como verificou). As colunas **Funcionou?** e **Como verificou** só podem ser
> preenchidas por quem executou e conferiu o resultado. Onde está `[preencher]`, a IA **não sabe** a
> resposta e não a inventou.

## 1. Resumo das utilizações

| ID | Ferramenta | Finalidade | Funcionou? (S/N) |
|----|------|-----------|------------|------------------|
| C1 | ChatGPT | Reformulação da descrição do CVC-ClinicDB como teste externo | A confirmar pelo membro |
| C2 | ChatGPT | Revisão da estrutura do repositório e comparação com os módulos existentes em `src/` | A confirmar pelo membro |
| C3 | ChatGPT | Verificação das instruções de execução face à documentação da unidade curricular | A confirmar pelo membro |
| C4 | ChatGPT | Verificação da origem dos passos de execução: clonar, instalar dependências, organizar `data/` e iniciar a aplicação | A confirmar pelo membro |
| C5 | ChatGPT | Comparação e consolidação do `PROTOCOLO.md` do GitHub com o `PROTOCOLO_PL09` | A confirmar pelo membro |
| C6 | ChatGPT | Clarificação da descrição do CVC-ClinicDB e da sua utilização como teste externo | A confirmar pelo membro |
| C7 | ChatGPT | Revisão e preenchimento do AI_LOG individual, mantendo por confirmar datas e verificações não documentadas | Em revisão pelo membro |
| L1 | Claude | Código base de dados, U-Net, avaliação, SAM zero-shot e primeira versão da afinação | A confirmar pelo membro |
| L2 | Claude | Esclarecimento sobre se o SAM já executava inferência ou apenas definia o modelo | Não aplicável — consulta/resposta; confirmar utilidade |
| L3 | Claude | Esclarecimento sobre a documentação e as decisões que fundamentaram `sam_finetune.py` | Não aplicável — consulta/resposta; confirmar utilidade |
| L4 | Claude | Comparação do código com o protocolo em PDF e identificação de desvios | A confirmar pelo membro |
| L5 | Claude | Revisão de `sam_finetune.py` segundo o protocolo e alterações ao `avaliar.py` | A confirmar pelo membro |
| L6 | Claude | Verificação da licença do SAM 2 através de pesquisa na Web | A confirmar pelo membro |
| L7 | Claude | Revisão do notebook e de `sam_ft_multi.py` para SAM 1 e SAM 2 | A confirmar pelo membro |
| L8 | Claude | Procura de uma forma alternativa de descarregar os pesos devido a um problema de certificado | A confirmar pelo membro |
| L9 | Claude | Reestruturação do `AI_LOG.md` e redação das entradas relativas às utilizações anteriores | A confirmar pelo membro |

## 2. Entradas — ChatGPT

> As entradas abaixo foram alinhadas com os IDs C1–C6 da tabela-resumo.

### C1 — Reformulação da descrição do CVC-ClinicDB
- **Pedido:** reformular a frase do protocolo que descreve o CVC-ClinicDB como conjunto de teste externo.
- **Proposta da IA:** explicitar que o CVC-ClinicDB é reservado à avaliação externa e não é utilizado para treino, seleção de modelos, escolha de limiares ou afinação de hiperparâmetros.
- **O que estava errado ou em falta:** a formulação precisava de deixar inequívoco que o conjunto externo não participa em decisões metodológicas.
- **Como verificou:** a proposta foi confrontada com o papel atribuído ao CVC-ClinicDB no protocolo do projeto. Confirmar se a redação foi efetivamente integrada no ficheiro final.

### C2 — Revisão da estrutura do repositório
- **Pedido:** comparar propostas de estrutura do repositório com o `src/` já existente.
- **Proposta da IA:** comparar os módulos existentes com a estrutura proposta e chamar a atenção para a necessidade de confirmar a função de `sam_finetune.py` e `sam_ft_multi.py` antes de os manter, integrar ou remover.
- **O que estava errado ou em falta:** existia informação repetida em secções diferentes e era necessário distinguir código efetivamente utilizado de módulos potencialmente obsoletos.
- **Como verificou:** revisão manual da estrutura e dos ficheiros do repositório. Confirmar se a comparação foi concluída e se as alterações sugeridas foram adotadas.

### C3 — Verificação das instruções de execução
- **Pedido:** verificar as instruções de execução face à documentação (Colab/Drive).
- **Proposta da IA:** comparar os passos de instalação, organização dos dados e execução da aplicação com o procedimento documentado.
- **O que estava errado ou em falta:** era necessário verificar se os comandos propostos correspondiam a instruções oficiais da unidade curricular ou a opções técnicas do grupo.
- **Como verificou:** comparação com os materiais da unidade curricular disponíveis. Confirmar quais os documentos efetivamente consultados.

### C4 — Origem dos passos de execução
- **Pedido:** verificar a origem dos passos de clonagem do repositório, instalação das dependências, colocação dos dados em `data/` e lançamento da aplicação.
- **Proposta da IA:** distinguir o que estava documentado nos materiais da unidade curricular do que era uma proposta técnica para utilizar o repositório.
- **O que estava errado ou em falta:** os comandos exatos não foram identificados como exigências do docente nos documentos consultados; devem ser apresentados como instruções técnicas do repositório, salvo confirmação documental em contrário.
- **Como verificou:** confronto com os materiais da unidade curricular disponíveis. Confirmar a lista exata de documentos consultados antes da submissão.

### C5 — Consolidação do `PROTOCOLO.md`
- **Pedido:** comparar e consolidar o `PROTOCOLO.md` do GitHub com o `PROTOCOLO_PL09`.
- **Proposta da IA:** organizar pergunta central, hipóteses, dados, divisões, hashes, métricas, condições experimentais, critérios de seleção e análises, mantendo os resultados pós-teste separados do protocolo.
- **O que estava errado ou em falta:** era necessário distinguir as regras definidas antes do teste dos resultados acrescentados posteriormente; a cronologia das alterações deve ser confirmada no histórico Git.
- **Como verificou:** comparação textual dos dois documentos. A verificação integral do histórico de commits e dos hashes permanece por confirmar.

### C6 — Clarificação do CVC-ClinicDB
- **Pedido:** esclarecer se as imagens do CVC-ClinicDB são fotogramas de vídeos e se são consecutivas.
- **Proposta da IA:** explicar que são fotogramas extraídos de sequências de vídeo, sem assumir que os 612 fotogramas correspondem a todos os frames consecutivos.
- **O que estava errado ou em falta:** a expressão «frames seguidos» podia sugerir uma sequência contínua e completa, o que não deve ser afirmado sem confirmação da documentação de origem.
- **Como verificou:** esclarecimento conceptual; os detalhes do processo de extração devem ser confirmados na documentação original do conjunto de dados.

### C7 — Revisão e preenchimento do AI_LOG individual
- **Pedido:** preencher os campos em falta no registo individual de utilização de IA.
- **Proposta da IA:** reorganizar as entradas ChatGPT/Claude, alinhar os IDs do resumo com as entradas detalhadas, descrever os pedidos e propostas documentados e assinalar como não confirmadas as datas e verificações que não constam do registo.
- **O que estava errado ou em falta:** existiam IDs desalinhados entre a tabela-resumo e as entradas detalhadas, entradas em falta e campos de verificação que não podiam ser preenchidos sem confirmação do membro.
- **Como verificou:** comparação com o ficheiro AI_LOG fornecido e com o contexto desta conversa. A versão final e as confirmações pessoais devem ser revistas pela própria membro.

## 3. Entradas — Claude (apoio ao código de U-Net e SAM)

### L1 — Código base do projeto
- **Pedido:** "Ajuda-nos a construir o código da U-Net e do SAM."
- **Proposta da IA:** `src/dados.py` (divisões 80/10/10 por seed com hash, Dataset, augmentation), `src/unet.py` (U-Net PyTorch, ResNet-34 ImageNet, Dice+BCE, early stopping e threshold escolhidos na validação, PNGs na resolução original), `src/avaliar.py` (Dice/IoU por imagem, bootstrap, bootstrap emparelhado, subgrupos, registo em CSV), `src/sam_prompts.py` (SAM ViT-B e SAM 2 com caixa/ponto/jitter, máscara escolhida pelo score), `src/sam_finetune.py` (1.ª versão) e `requirements.txt`.
- **O que estava errado ou em falta:**
  - O código **não foi executado** pela IA com os dados do projeto (só verificação de sintaxe); a IA avisou que podia haver ajustes de API.
  - A IA disse que os embeddings do SAM ocupavam ~1 GB para 900 imagens; estava **errado**: são ~2 MB por imagem em fp16 (~2 GB).
  - Não foram criados `prompts.py` nem `area.py` (secção 2.3 do protocolo); caixa/ponto ficaram em `sam_prompts.py`.
  - Cada execução cobre uma só combinação (divisão, seed); o protocolo exige 3 seeds × 3 divisões.
  - O notebook partilhado com a IA treina a U-Net em **TensorFlow/Keras**; por isso o `unet.py` (PyTorch) pode não ter sido usado. [confirmar e indicar qual a U-Net que entra nos resultados]
- **Como verificou:** [preencher; ex.: o `avaliar.py` corre sobre as previsões do grupo, `dice ≈ 2·iou/(1+iou)` verificado em todas as imagens, valores da U-Net comparados com a literatura do Kvasir-SEG]

### L2 — "O SAM já corre ou é só o modelo?"
- **Proposta da IA:** é código completo, mas nunca executado; listou o que ainda faltava (inferência do afinado, pipeline automático U-Net → caixa → SAM, app Gradio) e onde era mais provável falhar (nome do config do SAM 2, alinhamento do alvo na afinação).
- **O que estava errado ou em falta:** a IA sugeriu como teste de sanidade um Dice "à volta de 0,8–0,9" com caixa oráculo. É uma **expectativa da IA, sem fonte**; não usar como critério de aceitação.
- **Como verificou:** [preencher; ex.: Dice do zero-shot com caixa oráculo em 10 imagens de validação e valores publicados para o Kvasir-SEG]

### L3 — "Com base em que documento fizeste o `sam_finetune`?"
- **Resposta da IA:** o desenho vem do protocolo (encoder congelado, embeddings pré-calculados, Dice+BCE, early stopping na validação e as verificações da semana 8); a implementação vem do conhecimento prévio da API do `segment_anything` (`predictor.features`, `prompt_encoder`, `mask_decoder`, `postprocess_masks`, `ResizeLongestSide`). **Não consultou** o repositório oficial, o código do MedSAM nem nenhum artigo; lr 5e-5, jitter de treino até 10% e paciência 5 são escolhas da IA, sem fonte.
- **O que estava errado ou em falta:** a IA recomendou confirmar detalhes (assinatura do `mask_decoder`, `apply_boxes`) com o repositório oficial. a confirmar pelo membro; não há evidência no registo disponível
- **Como verificou:** [preencher; ex.: comparação com `predictor.py` e `modeling/mask_decoder.py` do repositório oficial]

### L4 — Comparação do código com o protocolo (PDF)
- **Proposta da IA:** lista de desvios: estrutura do `src/` face à secção 2.3; 3 seeds × 3 divisões não automatizado; zero-shot a escolher entre 3 máscaras vs afinado com 1 máscara (comparação H2 não é só "treino"); `registar()` nunca chamado; necessidade de registar o uso de IA e as verificações da secção 8.
- **O que estava errado ou em falta:** a IA afirmou uma data e semana do calendário ("11/11, semana 9") sem a derivar de uma fonte do grupo; **ignorar**; o calendário a seguir é o do protocolo e do Moodle.
- **Como verificou:** comparação das observações com as secções correspondentes do protocolo. A confirmação de cada desvio no código deve ser feita pelo membro/grupo.

### L5 — Reescrita de `sam_finetune.py` e alterações ao `avaliar.py`
- **Pedido:** refazer o `sam_finetune.py` com base no protocolo.
- **Proposta da IA:**
  - `sam_finetune.py`: ciclo 3 divisões × 3 seeds com `configs/sam_ft.yaml`; cada corrida parte dos pesos originais e guarda `config.yaml`, hash da divisão, `decoder.pt` e `info.yaml`; verificação automática de que os encoders não recebem gradientes; mDice de validação do zero-shot (uma máscara, mesmo pipeline) antes de treinar, com aviso se o afinado não o superar; `prever` com jitter e as mesmas seeds de caixas do zero-shot; teste e CVC só com `--protocolo-fechado`.
  - `avaliar.py`: **as funções de métricas não foram alteradas**; mudou o bloco de linha de comandos (`--part cvc`, erro relativo da área, registo em `paper/resultados.csv` com `--modelo`).
- **O que estava errado ou em falta:**
  - Não executado. Só funciona com o SAM ViT-B (a afinação do SAM 2 ficou fora desta versão).
  - Hiperparâmetros por validar.
  - No CSV, o campo "divisão" não tem significado para o CVC.
  - O `avaliar.py` é a peça partilhada do papel A5: a alteração tem de ser comunicada e revista (revisão cruzada A4 ↔ A5, PL11).
- **Como verificou:** o registo disponível não confirma que tenham sido verificados o output `[verificação] OK`, a descida da loss, o campo `ganho` em `info.yaml` ou a revisão cruzada do `avaliar.py`. Acrescentar apenas os testes efetivamente realizados e identificar quem reviu o ficheiro.


### L6 — Verificação da licença do SAM 2
- **Pedido:** verificar as condições de licença do SAM 2 através de pesquisa na Web.
- **Proposta da IA:** identificar a informação de licença aplicável ao modelo e aos respetivos materiais disponibilizados.
- **O que estava errado ou em falta:** o registo atual não contém a conclusão da pesquisa, a fonte consultada nem a confirmação de que a licença foi verificada na documentação oficial. Não reproduzir uma conclusão sobre a licença sem recuperar essa fonte.
- **Como verificou:** por completar pelo membro com a referência à página ou ficheiro oficial efetivamente consultado e a confirmação de que a licença se aplica aos pesos/código utilizados.

### L7 — Revisão do notebook e de `sam_ft_multi.py` (SAM 1 e SAM 2)
- **Pedido:** apoiar a revisão do notebook e da implementação de SAM 1/SAM 2, incluindo a afinação do SAM 2.
- **Proposta da IA:** rever a classe `SAM2` fornecida e propor alterações em `sam_ft_multi.py`, incluindo cálculo do hash da divisão a partir do ficheiro, verificação do congelamento dos módulos fora do descodificador, suporte para `--jitter` e `--n-prompts`, cache opcional das features e registo do ganho face ao zero-shot.
- **O que estava errado ou em falta:** a versão proposta não foi executada pela IA com os dados e pesos do projeto; recorria a atributos privados do predictor do SAM 2 (`_features`, `_orig_hw`, `_transforms`), pelo que a compatibilidade dependia da versão de `sam2`; o notebook considerado tinha apenas split 1 e seed 1, não cobrindo todas as repetições previstas. A origem da classe `SAM2` inicialmente fornecida deve ser atribuída a quem a escreveu.
- **Como verificou:** confirmar se o treino foi executado até ao fim, se o `info.yaml` foi gerado e se as previsões foram avaliadas com `avaliar.py`. Não há evidência suficiente no registo para assinalar estas verificações como concluídas.

### L8 — Descarregamento dos pesos do SAM 2
- **Pedido:** encontrar uma forma alternativa de descarregar os pesos quando o servidor da Meta apresentava um erro de certificado.
- **Proposta da IA:** apoio à identificação de uma via alternativa para obter os pesos sem depender da ligação que apresentava o erro.
- **O que estava errado ou em falta:** o registo disponível não especifica o método final utilizado nem comprova a origem e integridade do ficheiro descarregado.
- **Como verificou:** confirmar o ficheiro efetivamente utilizado, a sua origem, a correspondência com a versão/modelo pretendidos e, se disponível, o respetivo hash. Não declarar a integridade como verificada sem essa confirmação.

### L9 — Reestruturação do AI_LOG
- **Pedido:** melhorar este registo individual e organizar as utilizações anteriores de IA relacionadas com o projeto.
- **Proposta da IA:** reestruturação segundo a tabela da secção 8 e redação das entradas L1–L9 a partir da conversa; manteve as entradas C1–C6 e marcou como `[preencher]` tudo o que depende de confirmação do membro.
- **O que estava errado ou em falta:** as entradas L1–L9 foram redigidas pela própria IA; podem ter omissões. O membro tem de as conferir com o histórico real.
- **Como verificou:** revisão do conteúdo face ao histórico de interações disponível. Confirmar datas e verificações práticas antes da submissão.

## 4. Âmbito e validação humana

- A IA foi usada como apoio à programação, à redação, à comparação de documentos e à clarificação de procedimentos.
- O Claude **escreveu código** (U-Net, avaliação, SAM zero-shot e afinação), mas **não o executou com os dados nem com os pesos**: só correu verificações de sintaxe. Nenhum resultado experimental do projeto foi produzido pela IA.
- Afirmações da IA sem fonte ou obtidas na web (Dice esperado com caixa oráculo, hiperparâmetros, licença, valores SHA256) devem ser verificadas antes de entrarem no relatório.
- As decisões finais sobre protocolo, código e conteúdo submetido são da responsabilidade do grupo.
- Os valores do protocolo e das tabelas vêm dos ficheiros de resultados (`paper/resultados.csv`), não de descrições da IA.

---

**Membro:** José Peixoto — **Papel no grupo:**  A4

# AI_LOG

| Data | Ferramenta | Pedido (resumo do prompt) | O que foi aceite / alterado | Como verifiquei | 
| ----- | ----- | ----- | ----- | ----- | 
| 20/11/2026 | Gemini | Esclarecimento sobre a necessidade de correr `pip install` (`gradio`, `segment-anything`, `tf-keras` e `sam2` com `SAM2_BUILD_CUDA=0`) em cada sessão do Google Colab. | Aceite a explicação técnica do papel de cada biblioteca (ambiente temporário do Colab, compatibilidade da U-Net com Keras 2 via `tf-keras` e instalação do SAM 2 sem compilação CUDA). | Confirmei ao reiniciar a sessão do Colab que, sem a instalação, o `inferencia.py` lançava `ModuleNotFoundError` e ativava o modo `SIMULADO`, passando a carregar os modelos reais após o `pip install`. | 
| 20/11/2026 | Gemini | Explicação dos cartões de saída da interface após correr a U-Net (`mDice`, `mIoU`, área estimada, estabilidade, tempo e métricas por imagem) e de como avaliar a interface nesta fase. | Aceite a distinção entre métricas estáticas do conjunto de teste (lidas de `.npz`/`.csv`) e métricas calculadas em tempo real por imagem, bem como o plano de validação técnica (5 imagens com máscara real) e teste de usabilidade com utilizadores. | Corri a U-Net na interface com uma imagem de teste, conferi os valores apresentados (`seed 2`, `thr 0.70`, `mDice 0.905`, `mIoU 0.847`) e comparei com os requisitos do guião da PL10. | 
| 25/11/2026 | Gemini | Verificação dos ficheiros `app/app.py` e `src/inferencia.py` face ao guião da PL10 e atualização do `app.py` para calcular também a distância de Hausdorff (HD) quando a máscara real é carregada. | Aceite a verificação de conformidade com o Tema A do guião (separação treino/inferência, mesmo pré-processamento do treino e aviso de protótipo académico) e o código atualizado do `app.py` com cálculo de `HD95` e `HD máx` em píxeis via `distance_transform_edt` sobre os contornos. | Executei a interface com imagens do Kvasir-SEG e respetivas máscaras *ground truth*, confirmando o cálculo imediato de Dice, IoU, HD95 e HD máx e a sua coerência visual com a máscara sobreposta. | 
| 25/11/2026 | Gemini | Diagnóstico de `mDice`/`mIoU` vazios nos modelos afinados e atualização do `src/inferencia.py` para ler `resultados_finais_relatorio/tabela_global_3seeds.csv` (formato `Média ± DP` e siglas `ZS`/`FT`), separar decoders afinados de `caixa` e `ponto`, usar `multimask_output=False` nos afinados e carregar a U-Net com `tf_keras`. | Aceite a nova estrutura do `src/inferencia.py` com carregadores separados (`sam_ft_caixa`, `sam_ft_ponto`, `sam2_ft_caixa`, `sam2_ft_ponto`) e extração da média antes do separador `±`. Alterado: na primeira versão o filtro `_coluna` ainda excluía `\bdp\b`, o que rejeitava as colunas `mDice (Média ± DP)` e `mIoU (Média ± DP)`; pedi a versão final com esse filtro corrigido. | Inspecionei o log de arranque no Colab (checkpoints encontrados, tabela `tabela_global_3seeds.csv` lida e colunas detetadas) e confirmei na interface que o carregamento decorria sem `STUB` e com as métricas de referência preenchidas. | 
| 25/11/2026 | Gemini | Explicação do valor `1.00` na estabilidade do `SAM afinado` (com caixa) após a passagem para `multimask_output=False`. | Aceite o diagnóstico de que o `1.00` resulta de repetir 3 vezes a única máscara produzida pelo modelo afinado, e aceite a alteração sugerida no `app.py` para mostrar `—` ("1 só máscara") nos modelos afinados, à semelhança da U-Net. | Testei o `SAM afinado` com caixa na interface (`Estabilidade = 1.00`, `Dice = 0.887`, `HD95 = 122.7 px`) e confirmei no código que a estabilidade só faz sentido nos modelos Zero-Shot com 3 máscaras candidatas. | 
| 05/11/2026 | Claude | Interface Gradio: primeiro mockup, versão com tema, cartões e avisos, e separação `app.py` / `inferencia.py` com a função `predict(img, prompt, modelo)` (stub enquanto os modelos não estavam prontos); modos de prompt (ponto, caixa). | Aceite a estrutura da interface e o contrato do `predict`. Erros da IA que apanhei: a primeira versão deixava escolher prompt de ponto com a U-Net, que não usa prompts (passou a depender do modelo), e incluía uma opção «Automático» que não corresponde aos meus modelos (removida). | Executei a interface no Colab com imagens do Kvasir-SEG e confirmei o clique e a caixa na máscara simulada. | 
| 12/11/2026 | Claude | `src/inferencia.py` com U-Net (Keras), SAM e SAM 2 (com e sem afinação) a ler os pesos da pasta `P2_unet`, seed da U-Net escolhida pelo mDice de validação e mDice/mIoU de cada modelo lidos de uma tabela. | Aceite a estrutura (carregamento único, `predict`, fallback `SIMULADO`). Erros da IA encontrados depois: (1) `BASE` com `parents[1]` apontava para `P2_app` e não para os modelos; (2) o filtro `\bdp\b` em `_coluna` rejeitava as colunas «Média ± DP» da tabela final; (3) não previa checkpoints afinados separados por prompt (caixa/ponto) nem a tabela `tabela_global_3seeds.csv`. | Arranque no Colab com o log dos checkpoints encontrados, tabela lida e colunas detetadas, sem `STUB`. | 
| 12/11/2026 | Claude | Desenhar a caixa a arrastar o rato, em vez de dois cliques, na interface. | Proposta: `gr.ImageEditor` com pincel, em que a caixa é o retângulo que envolve o risco e um toque conta como ponto. Não adotada na versão final (mantidos os 2 cliques com `select`). | A IA só testou o cálculo ponto/caixa com riscos sintéticos; não foi testado no navegador. | 
| 25/11/2026 | Claude | Rever `app.py` e `inferencia.py` face à PL10 e acrescentar a máscara real e o HD. | Aceite a lista de conformidade com a PL10 (inferência separada do treino, pré-processamento igual ao do treino, aviso de protótipo). Apontados pela IA: estabilidade sempre `1.00` nos modelos afinados (3 cópias da mesma máscara); `preparar_gt` não aceita máscaras 0/1 nem avisa de máscara de outra imagem; falta a verificação numérica notebook vs aplicação em 5 imagens (script fornecido). A IA testou a função `hausdorff` com discos sintéticos (iguais → 0; deslocados 10 px → 10). | Corri o código e não era o que esperava. |


---

**Membro:** Daniel Moreira — **Papel no grupo:**  A5

Assistente usado: Claude (Anthropic). Cada linha diz o que a IA propôs, se estava correto e como foi verificado.

| Proposta da IA (código ou afirmação) | Funcionou / estava correta? (S/N) | O que estava errado ou em falta | Como verificou (output, shape, métrica) |
|---|---|---|---|
| O desvio de 0.0000 entre seeds do SAM 2 afinado no CVC-ClinicDB indica que os pesos afinados não estavam a ser carregados | S | A função de carregamento dos pesos afinados não os aplicava corretamente | Depois da correção o desvio passou a 0.0039 (caixa) e 0.0038 (ponto), e o mDice mudou de 0.9204 para 0.9244 e de 0.7352 para 0.8719 |
| O protocolo descrevia a U-Net com Albumentations, Dice Loss e máx. 100 épocas | S (a descrição estava errada) | A U-Net é em Keras, com loss Dice+BCE, duas fases (≤25 e ≤80 épocas) e augmentation de flips, rot90, brilho e contraste | Leitura da célula de treino do notebook (`augment`, `dice_bce`, fases 1A e 1B) |
| O protocolo dizia «SAM 2 caixa: 28 épocas em 1h15» | S (a frase estava errada) | Os `info.yaml` dão entre 7 e 22 épocas por run; os tempos de treino não foram registados | `epocas_feitas` nos 12 `info.yaml` (7, 13, 8, 12, 12, 21, 9, 16, 8, 18, 8, 22) |
| O protocolo dizia que o SAM afinado escolhe a máscara por `argmax` do score | S (a frase estava errada) | O `argmax` é só do zero-shot; o afinado usa uma única máscara (`multimask_output=False`) | `predict(...)` em `2.py` e `3.py` |

## Pedidos obrigatórios (completar)

| Semana | Pedido | Resultado e verificação |
|---|---|---|
| 8 (A4) | Loop de afinação do descodificador do SAM com embeddings pré-calculados e Dice+BCE | a preencher: encoder sem gradientes, loss a descer, Dice de validação acima do zero-shot |
| 9 (A1) | Identificar fugas de dados, métricas inadequadas e comparações injustas no PROTOCOLO.md | ver anexo C do `PROTOCOLO.md` |
| 14 (todos) | Marcar cada frase da discussão como suportada ou não pelos números | a preencher |


