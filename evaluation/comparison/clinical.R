# Run from the repository root. Read only the released observations and endpoints.
suppressPackageStartupMessages({
    library(kml3d)
    library(survival)
})
args <- commandArgs(TRUE)
cohort <- match.arg(args[1], c("PBC2", "AIDS", "HEART", "PAQUID"))
out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
out <- normalizePath(out)
archive <- "evaluation/2026-11-09"
for (file in c("association.R", "longTAPIO_trajectories.R")) {
    source(file.path(archive, "reference_sources/TAPIO/R", file))
}
read_table <- function(suffix) {
    path <- sprintf("data/clinical_%s_%s.csv", cohort, suffix)
    read.csv(unz(file.path(archive, "benchmark_inputs.zip"), path))
}
d <- read_table("long")
s <- read_table("survival")
ids <- sort(intersect(d$subject, s$id))
s <- s[match(ids, s$id), ]
d <- d[d$subject %in% ids, ]
stopifnot(!anyDuplicated(s$id), all(complete.cases(s)), all(ids == s$id))
k <- if (cohort == "HEART") 2L else 3L

# Same 32-point absolute-time grid as TS2Vec and VaDER in real_one.py.
grid <- seq(min(d$time), max(d$time), length.out = 32)
markers <- sort(unique(d$outcome))
series <- function(m) {
    obs <- d[d$outcome == m, ]
    default <- mean(obs$y)
    result <- vapply(ids, function(id) {
        v <- obs[obs$subject == id, ]
        if (!nrow(v)) return(rep(default, length(grid)))
        if (length(unique(v$time)) == 1) return(rep(mean(v$y), length(grid)))
        approx(v$time, v$y, xout = grid, rule = 2, ties = mean)$y
    }, numeric(length(grid)))
    as.vector(result)
}
x <- vapply(markers, series, numeric(length(grid) * length(ids)))
colnames(x) <- paste0("M", markers)
x <- scale(x, center = TRUE, scale = FALSE)
x <- sweep(x, 2, sqrt(colMeans(x^2)) + 1e-6, "/")
stopifnot(all(is.finite(x)))
subject <- rep(ids, each = length(grid))
# kml3d may create a checkpoint. Keep it outside the repository.
setwd(tempdir())
record <- function(method, rep, group) {
    stopifnot(length(group) == nrow(s), !anyNA(group), length(unique(group)) == k)
    g <- as.integer(factor(group))
    score <- match(g, order(tapply(s$time, g, mean)))
    value <- concordance(Surv(time, event) ~ score, data = s, timefix = FALSE)
    test <- survdiff(Surv(time, event) ~ factor(g), data = s)
    row <- data.frame(cohort, method, replicate = rep, k, n = nrow(s), events = sum(s$event),
                      C_index = value$concordance, logrank_chisq = test$chisq,
                      observed_clusters = length(unique(g)), min_cluster = min(table(g)))
    write.csv(row, target(method, rep), row.names = FALSE)
    message(cohort, " ", method, " ", rep, " C=", round(value$concordance, 4))
}
target <- function(method, rep) file.path(out, sprintf("%s_%s_%02d.csv", cohort, method, rep))
if (!file.exists(target("DTW", 1))) {
    seqs <- lapply(ids, function(id) x[subject == id, , drop = FALSE])
    distances <- proxy::dist(seqs, method = function(a, b) dtw::dtw(a, b, distance.only = TRUE)$distance)
    stopifnot(attr(distances, "Size") == length(ids), all(is.finite(distances)))
    record("DTW", 1, cluster::pam(as.dist(distances), k = k)$clustering)
}
traj <- aperm(array(x, c(length(grid), length(ids), ncol(x))), c(2, 1, 3))
for (i in seq_len(10)) {
    if (!file.exists(target("kml3d", i))) {
        set.seed(30000 + i)
        obj <- clusterLongData3d(traj = traj, idAll = as.character(ids),
                                 time = seq_along(grid), varNames = colnames(x))
        kml3d(obj, nbClusters = k, nbRedrawing = 10, toPlot = "none",
              parAlgo = parKml3d(imputationMethod = "copyMean"))
        record("kml3d", i, getClusters(obj, k))
    }
    for (mode in c("first", "random_weighted")) {
        method <- if (mode == "first") "TAPIO_PC1" else "TAPIO_weighted"
        if (file.exists(target(method, i))) next
        set.seed(30000 + i)
        group <- longTAPIO_trajectories(x, user_id = subject, k = k, levels = 4,
                    n_trees = 500, method = "ward.D2", n_features = 2,
                    replace = TRUE, do.leveling = TRUE, pca_selection = mode)$cl
        record(method, i, group)
        gc()
    }
}
