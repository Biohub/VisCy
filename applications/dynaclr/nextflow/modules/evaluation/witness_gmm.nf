// Witness-GMM Stage-A labels: one task per label-source YAML.
// Reads the per-marker embedding zarrs (read-only) and writes the annotation
// CSV that LINEAR_CLASSIFIERS consumes to {output_dir}/labels/.

process WITNESS_GMM {
    executor 'local'

    input:
    val ready         // dependency signal: per-experiment zarr writes are done
    val witness_yaml
    val workspace_dir

    output:
    val 'done', emit: done

    script:
    """
    uv run --project=${workspace_dir} --package=dynaclr \
        dynaclr witness-gmm-labels -c ${witness_yaml}
    """
}
