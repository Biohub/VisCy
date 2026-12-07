// Run dynaclr prepare-eval-configs to generate per-step YAML configs.
// Prints a JSON manifest to stdout; we capture it as the process output.
// embeddings_glob is '' in the predict-based flow; eval_from_embeddings passes
// its glob so witness-GMM / linear-classifier configs read the selected stores.

process PREPARE_CONFIGS {
    executor 'local'

    input:
    path eval_config
    val embeddings_glob
    val workspace_dir

    output:
    path 'manifest.json', emit: manifest

    script:
    def glob_arg = embeddings_glob ? "--embeddings-glob '${embeddings_glob}'" : ''
    """
    uv run --project=${workspace_dir} --package=dynaclr \
        dynaclr prepare-eval-configs -c ${eval_config} ${glob_arg} > manifest.json
    """
}
