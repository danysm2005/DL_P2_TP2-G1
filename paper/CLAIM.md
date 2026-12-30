# Lista de Verificação CLAIM — Projeto P2 (DL_P2_TP2-G1)

Baseada em Mongan et al. (2020), *Checklist for Artificial Intelligence in Medical Imaging (CLAIM)*. Os itens não cobertos no âmbito do semestre estão marcados como **pós-semestre**.

| Secção CLAIM | Item | Estado | Evidência / Observações |
| :--- | :--- | :---: | :--- |
| **Título / Resumo** | Identificação clara da tarefa (segmentação de pólipos) e dos métodos (U-Net, SAM, SAM 2) | ✅ | Relatório (Título e Resumo) e `README.md` |
| **Introdução** | Enquadramento clínico, utilizador (gastroenterologista) e hipótese central (H1–H5) | ✅ | `PROTOCOLO.md` (Secção 1) e Relatório (Secção 1) |
| **Dados — Origem** | Datasets públicos com citação e licença (Kvasir-SEG, Jha et al. 2020; CVC-ClinicDB, Bernal et al. 2015) | ✅ | `README.md`, `PROTOCOLO.md` (Secção 2) |
| **Dados — Pré-processamento** | Verificação de 1000 pares, 333 resoluções (`data/resolucoes.csv`), regra única de binarização `pixel > 127` | ✅ | `PROTOCOLO.md` (Secção 2.1), `src/dados.py` |
| **Dados — Divisão** | 3 divisões 80/10/10 (`data/splits_seed{1,2,3}.json`) com hashes SHA-256 congelados antes do teste | ✅ | `PROTOCOLO.md` (Secção 3.1) |
| **Dados — Agrupamento** | Limitação de ausência de ID de doente no Kvasir-SEG e correlação de sequências no CVC-ClinicDB declarada | ✅ | `PROTOCOLO.md` (Secção 4) e Relatório (Secção 6) |
| **Dados — Anotação / Ground Truth** | Máscaras de referência originais avaliadas na resolução nativa (apenas a previsão é redimensionada) | ✅ | `src/avaliar.py`, `PROTOCOLO.md` (Secção 5.4) |
| **Modelo — Baseline e Avançados** | ResNet-34 U-Net (352×352, 2 fases), SAM ViT-B e SAM 2 Hiera-S (zero-shot e fine-tuning do decoder) | ✅ | `notebooks/1_unet_sam_analise.py`, `src/sam_ft_multi.py`, `configs/sam_ft.yaml` |
| **Treino — Seleção de Modelo** | Early stopping, escolha de threshold da U-Net (0.3–0.7) e checkpoints selecionados exclusivamente na validação | ✅ | `PROTOCOLO.md` (Secção 9) |
| **Avaliação — Métricas** | mDice, mIoU, erro relativo da área, falhas Dice < 0.5, HD95 e HD máx (Kvasir-SEG e CVC-ClinicDB) | ✅ | `paper/resultados.csv`, `paper/todos_resultados_consolidados.csv` |
| **Avaliação — Incerteza Estatística** | IC 95% por bootstrap (2000 reamostragens) e bootstrap emparelhado vs. U-Net | ✅ | `tabela_global_3seeds.csv`, `tabela_diferencas_emparelhadas_vs_unet.csv` |
| **Avaliação — Robustez e Subgrupos** | Jitter na caixa (0/5/10/20%, 5 reps), ponto aleatório (5 reps) e subgrupos (`<2%`, reflexos, bordos) | ✅ | `tabela_jitter_*.csv`, `tabela_subgrupos_oficial_avaliar.csv` |
| **Avaliação — Teste Externo** | Avaliação sem re-treino no CVC-ClinicDB (612 imagens) | ✅ | `notebooks/3_cvc.py`, `tabela_5_generalizacao_cvc_completa.csv` |
| **Calibração e XAI** | Temperature Scaling (ECE e Brier), curva Risco-Cobertura, Seg-Grad-CAM e curva de deleção na U-Net | ✅ | `tabela_calibracao_unet.csv`, `tabela_auc_delecao_unet.csv`, `fig_gradcam_unet.png` |
| **Análise de Erros** | Top 10 piores casos por modelo e visualização comparativa | ✅ | `tabela_7_top10_piores_casos.csv`, `fig_10_piores_casos.png`, `fig_sucessos_falhas.png` |
| **Aplicação e Segurança** | Protótipo Gradio com aviso explícito de uso académico e ausência de calibração em mm² | ✅ | `app/app.py`, `app/inferencia.py` |
| **Registo de IA e Reprodutibilidade** | `AI_LOG.md` preenchido por todos os membros, `requirements.txt` e tag `v2-final` | ✅ | `AI_LOG.md`, `requirements.txt` |
| **Validação clínica prospetiva / multi-centro** | Teste em hospital real com divisão garantida por doente e calibração métrica em mm² | ⏳ pós-semestre | Planeado para continuação para artigo |
| **Pipeline automático U-Net → Caixa → SAM 2 FT** | Avaliação quantitativa do *pipeline* automático (exploratório pós-protocolo) no Kvasir-SEG e CVC-ClinicDB | ✅ (exploratório) | `tabela_pipeline_automatico_unet_sam2.csv`, `paper/resultados.csv` (integração na app Gradio fica para trabalho futuro) |
| **Comparação com MedSAM e vídeo SAM 2** | Benchmarking adicional em sequências de vídeo e modelos fundacionais médicos | ⏳ pós-semestre | Planeado para continuação para artigo |
