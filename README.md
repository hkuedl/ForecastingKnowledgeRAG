# Forecasting Knowledge RAG

## Paper and Framework

This repository provides the implementation of the research paper **Evidence-Grounded Knowledge Support for Load Forecasting Using Retrieval-Augmented LLMs**.

The framework makes knowledge from load forecasting literature accessible through **professional question answering** and **scenario-specific method recommendation**. It brings together source passages and structured relationships across studies, helping users understand research findings and assess their relevance to a forecasting problem. Responses are grounded in the retrieved evidence and cite the supporting literature.

<p align="center">
  <img src="assets/overall-framework.png" alt="Overall framework" width="900">
</p>

## Installation and Usage

### Repository structure

```text
ForecastingKnowledgeRAG/
├── assets/                  # Framework illustration
├── configs/                 # Model and pipeline settings
├── data/papers/             # Input paper PDFs
├── prompts/                 # Instructions for extraction and generation
├── schemas/                 # Structured knowledge and answer formats
├── src/forecasting_rag/     # Knowledge construction, retrieval, and generation
├── runs/                    # Generated knowledge bases and query results
└── pyproject.toml           # Package dependencies and CLI entry point
```

`runs/` is created during execution. Input papers and generated artifacts are excluded from Git.

### Installation

Use Python 3.11 or later on Linux, macOS, or Windows through WSL. Run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[pdf]"
```

Set `OPENAI_API_KEY` in your shell environment, then choose your chat and embedding models by replacing the two `model: null` entries in `configs/providers.yaml`. The chat model must support Chat Completions with JSON-object output. To use a compatible provider, set `OPENAI_BASE_URL` to its versioned API base URL.

### Prepare your papers

Place the original PDFs in `data/papers/`, for example:

```text
data/papers/
├── paper-001.pdf
└── paper-002.pdf
```

Generate `data/manifest.json`, which records each paper's ID, relative path, and SHA-256 hash:

```bash
forecasting-rag prepare --execute
```

Omit `--execute` to preview the collection, or add `--input-dir /path/to/papers` to use another directory. Existing manifests are preserved; use `--overwrite` with `--execute` to replace one. You can add citation metadata (`title`, `authors`, `year`, and `doi`) to the manifest before building the knowledge base.

During ingestion, PDFs are converted to page-marked Markdown in `runs/default/sources/`. Scanned papers require OCR beforehand. If you already have Markdown files, set `input_format: markdown` in `configs/corpus.yaml` and place them in the input directory before running `prepare`. Each file must begin with `<!-- PDF page 1 -->` and retain its page markers.

### Build the knowledge base

After preparing the corpus and configuring the models, run the build stages in order:

```bash
for stage in ingest index-text extract assemble normalize index-concepts link; do
  forecasting-rag "$stage" --all --execute || exit 1
done
```

`--all` uses every paper in the manifest. To work with a subset, replace it with `--ids paper-001 paper-002` and use the same selection throughout the build and subsequent queries. The `prepare` command scans the input directory and does not require either option.

The build stops if a stage fails. Once the cause is resolved, rerun that stage with `--retry-failed`; completed items are reused. Build and query commands without `--execute` show the planned operation.

### Ask a question or request a recommendation

```bash
forecasting-rag query --all --question "Which methods address limited historical load data?" --execute
forecasting-rag query --all --question "Recommend a method for hourly building load forecasting." --task recommendation --execute
```

Each query saves its rendered answer (`answer.md`), structured answer, citations, and retrieval trace under `runs/default/queries/<query-id>/`.

Pipeline settings are available in `configs/` and can also be overridden at the command line. For example, choose a different output directory with `--set corpus.run_dir=runs/my-corpus` before the command name. Keep the configuration, prompts, schemas, manifest, and paper selection consistent across a run; use a new run directory when changing them.

## Examples

The following examples illustrate the two main functions of the system: professional question answering about holiday effects in load forecasting, and scenario-specific method recommendation for cross-regional forecasting with limited target data.

<details open>
<summary><strong>Example 1: Professional Question Answering</strong></summary>

**Question**

> <sub><em>What methods have been used to account for holidays and special-day effects in load forecasting, and how do these methods differ from conventional calendar-feature encoding?</em></sub>

**Reference Answer**

> <sub>Electricity demand on holidays and other special days often deviates from regular daily and weekly patterns because industrial activity, commercial schedules, and residential behavior change. These effects may also extend to adjacent days, consecutive holidays, and bridge days. Moreover, different holidays can produce distinct intraday load profiles, making a single binary holiday indicator insufficient in many cases.</sub>
>
> <sub>Conventional calendar-feature encoding introduces variables such as hour of day, day of week, weekend status, and a generic holiday indicator into a forecasting model. Some approaches also remove holiday observations or treat holidays as Sundays. Ziel systematically compared these treatments using German electricity demand data and demonstrated that the choice of holiday representation can substantially affect forecasting accuracy [1]. More detailed feature-based approaches distinguish individual holidays and model their effects at different hours. Kim, for example, incorporated hourly special-day effects into a seasonal autoregressive model, allowing holiday impacts to vary throughout the day rather than applying a uniform daily adjustment [2].</sub>
>
> <sub>**Similar-day methods** use historical holidays with comparable characteristics as forecasting references. Song et al. proposed a fuzzy linear regression approach based on load profiles from previous occurrences of the same holiday, exploiting their recurring consumption patterns to forecast future holiday demand [3]. Unlike generic calendar indicators, these methods directly utilize historical special-day profiles, although their effectiveness depends on the availability of suitable historical observations.</sub>
>
> <sub>**Rule-based and specialized seasonal models** modify the historical reference or seasonal structure used for forecasting. Arora and Taylor developed a rule-based triple-seasonal SARMA framework that associates future special days with relevant historical patterns while accounting for intraday, intraweek, and annual seasonality [4]. Trull et al. further introduced discrete-interval moving seasonalities into a multiple-seasonal Holt–Winters model, treating holidays and bridge days as distinct seasonal patterns within the forecasting model [5]. These approaches therefore incorporate special-day knowledge into the forecasting mechanism itself rather than relying solely on additional input features.</sub>
>
> <sub>**Specialized models and data-driven classification** provide another way to capture heterogeneous holiday behavior. Kim et al. classified special days into five types and trained separate neural networks to predict their normalized load profiles, combined with fuzzy models for estimating maximum and minimum load levels [6]. López et al. proposed an automatic classification procedure that discovers distinct special-day categories from historical load profiles, merging similar categories to avoid unnecessary complexity and overfitting [7].</sub>
>
> <sub>Overall, conventional calendar encoding mainly informs the model when a holiday occurs, whereas more advanced methods explicitly account for how different special days influence electricity demand. This can be achieved through finer holiday classification, historical similar-day selection, modified seasonal structures, or specialized forecasting models. The literature therefore supports modeling holidays according to their behavioral characteristics and temporal context rather than treating them as a homogeneous category.</sub>

**References**

> <sub>[1] F. Ziel, "Modeling public holidays in load forecasting: A German case study," *Journal of Modern Power Systems and Clean Energy*, vol. 6, pp. 191–207, 2018. [DOI](https://doi.org/10.1007/s40565-018-0385-5).</sub>
>
> <sub>[2] M. S. Kim, "Modeling special-day effects for forecasting intraday electricity demand," *European Journal of Operational Research*, vol. 230, no. 1, pp. 170–180, 2013. [DOI](https://doi.org/10.1016/j.ejor.2013.03.039).</sub>
>
> <sub>[3] K. B. Song, Y. S. Baek, D. H. Hong, and G. Jang, "Short-term load forecasting for the holidays using fuzzy linear regression method," *IEEE Transactions on Power Systems*, vol. 20, no. 1, pp. 96–101, 2005. [DOI](https://doi.org/10.1109/TPWRS.2004.835632).</sub>
>
> <sub>[4] S. Arora and J. W. Taylor, "Rule-based autoregressive moving average models for forecasting load on special days: A case study for France," *European Journal of Operational Research*, vol. 266, no. 1, pp. 259–268, 2018. [DOI](https://doi.org/10.1016/j.ejor.2017.08.056).</sub>
>
> <sub>[5] O. Trull, J. C. García-Díaz, and A. Troncoso, "One-day-ahead electricity demand forecasting in holidays using discrete-interval moving seasonalities," *Energy*, vol. 231, Art. no. 120966, 2021. [DOI](https://doi.org/10.1016/j.energy.2021.120966).</sub>
>
> <sub>[6] K. H. Kim, H. S. Youn, and Y. C. Kang, "Short-term load forecasting for special days in anomalous load conditions using neural networks and fuzzy inference method," *IEEE Transactions on Power Systems*, vol. 15, no. 2, pp. 559–565, 2000. [DOI](https://doi.org/10.1109/59.867141).</sub>
>
> <sub>[7] M. López, C. Sans, and S. Valero, "Automatic classification of special days for short-term load forecasting," *Electric Power Systems Research*, vol. 202, Art. no. 107533, 2022. [DOI](https://doi.org/10.1016/j.epsr.2021.107533).</sub>

</details>

<details open>
<summary><strong>Example 2: Scenario-Specific Method Recommendation</strong></summary>

**Question**

> <sub><em>I need to forecast electricity demand in Victoria (VIC), Australia, but only have 30 days of historical load data available for this region. However, much longer historical records are available from New South Wales (NSW) and Queensland (QLD). All three datasets are recorded at 30-minute intervals, and the task is to predict the load over the next 24 hours. What forecasting model would you recommend to effectively transfer knowledge from the source regions to VIC while accounting for differences in regional load characteristics?</em></sub>

**Recommended Approach**

> <sub>I recommend a **GRU-based transfer learning framework with region-invariant and region-specific representation learning**. The key challenge is not simply the limited amount of target-domain data, but also the heterogeneity among the three regions. Although NSW, QLD, and VIC share common temporal patterns, their load levels and consumption dynamics may differ. Directly pooling their data or transferring a source model without adaptation may therefore introduce negative transfer.</sub>
>
> <sub>A relevant direction is to explicitly separate transferable temporal patterns from regional characteristics. Zhang et al. (2026) proposed a spatiotemporal load forecasting framework based on invariant–specific representation decomposition. Their approach separates region-invariant representations from region-specific components and employs orthogonality constraints to reduce information leakage between the two. Cross-regional similarity alignment is then used to improve generalization to unseen regions. The study considers both zero-shot and few-shot forecasting settings, making this approach particularly relevant to the present problem [1].</sub>
>
> <sub>For the forecasting backbone, I suggest using a GRU network, which provides a relatively compact architecture for learning temporal dependencies. Zuo et al. (2026) developed a heterogeneity-aware cross-regional load forecasting framework using GRU-based local models and proxy models. Through knowledge distillation, their framework enables regions to share common predictive information while retaining region-specific characteristics. Their study on multiple European regions further demonstrates the importance of balancing collaborative learning with local adaptation under heterogeneous load distributions [2].</sub>
>
> <sub>In the present setting, the GRU encoder can first be trained using the historical data from NSW and QLD to learn common temporal representations. These representations can be separated into shared and region-specific components, with an alignment constraint applied primarily to the shared component. The pretrained model can then be adapted to VIC using its 30 days of historical observations. Given the limited target-domain data, I recommend retaining most of the shared encoder parameters and focusing fine-tuning on the region-specific component and forecasting head. This allows the model to exploit the longer source-domain records without assuming that the three regions follow identical load patterns.</sub>
>
> <sub>The use of information from another geographical region also has direct support from electricity load forecasting research. Obst et al. (2021), in their study of electricity demand forecasting during the COVID-19 lockdown in France, demonstrated that information from Italy could be transferred to improve French load predictions. Their approach used generalized additive models with fine-tuning to adapt the target model to changing consumption patterns, illustrating how external regional information can complement limited or insufficient local observations [3].</sub>
>
> <sub>Source-domain selection should also be considered to reduce negative transfer. Wei et al. (2024) proposed a source-domain selection method combining Wasserstein distance and the maximal information coefficient, followed by model pretraining and fine-tuning. Although their experiments were conducted on natural gas load data rather than electricity demand, the study provides relevant evidence that source-domain similarity should be considered before transferring forecasting models [4]. For the current task, I would compare NSW-only, QLD-only, and joint-source pretraining to determine whether both source regions contribute useful information to VIC.</sub>
>
> <sub>Overall, a **GRU-based invariant–specific representation learning framework with target-specific fine-tuning** is my primary recommendation. It addresses both the limited target-domain data and the regional heterogeneity, while maintaining a relatively manageable model structure. A conventional GRU with source-domain pretraining and fine-tuning should also be included as a baseline to evaluate whether explicit representation separation provides additional benefits.</sub>

**References**

> <sub>[1] Zhang, Y., Yuan, B., Huang, S., Wang, Y., and Gao, X. (2026). A Transferable Spatiotemporal Load Forecasting Framework via Invariant–Specific Representation Decomposition. *International Journal of Electrical Power & Energy Systems*, 176, 111759. [DOI](https://doi.org/10.1016/j.ijepes.2026.111759).</sub>
>
> <sub>[2] Zuo, Z., Ye, H., Li, J., and Ge, Y. (2026). A Robust and Heterogeneity-Aware Federated Learning Framework with Knowledge Distillation for Cross-Regional Load Forecasting. *IEEE Transactions on Smart Grid*. [DOI](https://doi.org/10.1109/TSG.2026.3660096).</sub>
>
> <sub>[3] Obst, D., de Vilmarest, J., and Goude, Y. (2021). Adaptive Methods for Short-Term Electricity Load Forecasting During COVID-19 Lockdown in France. *IEEE Transactions on Power Systems*, 36(5), 4754–4763. [DOI](https://doi.org/10.1109/TPWRS.2021.3067551).</sub>
>
> <sub>[4] Wei, N., et al. (2024). Short-term Load Forecasting Based on WM Algorithm and Transfer Learning Model. *Applied Energy*, 353, 122087. [DOI](https://doi.org/10.1016/j.apenergy.2023.122087).</sub>

</details>
