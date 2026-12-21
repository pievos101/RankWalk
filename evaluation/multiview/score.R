# Read both views once. The leading block is the matched original fit.
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
path <- args[1]
seed <- as.integer(args[2])
k <- as.integer(args[3])
d <- read.csv(file.path(path, "targets.csv"))
values <- readBin(file.path(path, "views.bin"), "double",
                  n = file.size(file.path(path, "views.bin")) / 8)
stopifnot(length(values) %% (2 * nrow(d)) == 0, all(is.finite(values)))
views <- matrix(values, nrow = nrow(d), byrow = TRUE)
simulation <- "cluster" %in% names(d)
fit <- function(x) {
    x <- scale(x)
    x[!is.finite(x)] <- 0
    set.seed(seed)
    kmeans(x, k, nstart = if (simulation) 50 else 100)$cluster
}
groups <- data.frame(original = fit(views[, seq_len(ncol(views) / 2)]),
                     multiview = fit(views))
if (simulation) {
    write.csv(groups, file.path(path, "labels.csv"), row.names = FALSE)
} else {
    evaluate <- function(group) {
        # The source protocol orders clusters by observed follow-up.
        times <- tapply(d$time, group, mean)
        score <- match(group, order(times))
        value <- concordance(Surv(time, event) ~ score, data = d, timefix = FALSE)
        test <- survdiff(Surv(time, event) ~ factor(group), data = d)
        data.frame(n = nrow(d), events = sum(d$event), k = k,
                   C_index = unname(value$concordance), chisq = test$chisq)
    }
    scores <- do.call(rbind, lapply(groups, evaluate))
    write.csv(data.frame(method = rownames(scores), scores),
              file.path(path, "scores.csv"), row.names = FALSE)
}
