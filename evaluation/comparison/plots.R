# Adapted from the plotting section of experiments/sim_long_TimeAligned_DEEP_FINAL.R.
suppressPackageStartupMessages(library(ggplot2))
out <- "paper/latex/Figures"
results <- "evaluation/comparison/results"
dat <- read.csv(file.path(results, "simulation_runs.csv"))
methods <- c("RankWalk_MV", "RankWalk_SV", "fPCA", "DTW", "kml3d", "TS2Vec", "VaDER")
# Plotmath renders the actual subscripts on both axes, including sampling labels.
variant_labels <- function(x) {
    as.expression(lapply(x, function(item) {
        if (!startsWith(item, "RankWalk_")) return(item)
        variant <- substr(item, 10, 11)
        suffix <- substring(item, 12)
        bquote(plain(RankWalk)[plain(.(variant))] * .(suffix))
    }))
}
colours <- setNames(c("#E78AC3", "#B3B3B3", "#A6D854", "#FC8D62", "#8DA0CB",
                      "#F16D70", "#66C2A5"), methods)
saveplot <- function(plot, name, w = 6.4, h = 5.4) {
    ggsave(file.path(out, paste0(name, ".pdf")), plot, device = cairo_pdf,
           width = w, height = h, units = "in", bg = "white")
}
base <- theme_minimal(base_size = 14) +
    theme(panel.grid.major.y = element_blank(), axis.text = element_text(colour = "grey20"),
          axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "none")
violins <- function(p) {
    p + scale_x_discrete(labels = variant_labels) + geom_violin(trim = FALSE, alpha = .4, colour = NA, scale = "width") +
        geom_boxplot(width = .15, outlier.shape = NA, alpha = .7, linewidth = .38) +
        geom_point(position = position_jitter(width = .08, height = 0, seed = 10802),
                   alpha = .4, size = 1.05) +
        labs(x = "Method", y = "Adjusted Rand Index (ARI)") + base
}
dominance <- list()
for (setting_name in c("S1_clean", "S1_noisy", "S2_regular")) {
    z <- subset(dat, setting == setting_name)
    z$method <- reorder(factor(z$method, levels = rev(methods)), z$ARI, median)
    p <- violins(ggplot(z, aes(method, ARI, fill = method))) +
        scale_fill_manual(values = colours) + coord_flip(ylim = c(0, 1))
    saveplot(p, setting_name)

    # Pair by replicate even when one fit is absent. The column beats the row.
    pair <- merge(z, z, by = "replicate", suffixes = c(".col", ".row"))
    pair <- transform(pair, column_wins = as.integer(ARI.col - ARI.row > 1e-10),
                      row_wins = as.integer(ARI.row - ARI.col > 1e-10), paired = 1L)
    m <- aggregate(cbind(column_wins, row_wins, paired) ~ method.row + method.col, pair, sum)
    m$ties <- m$paired - m$column_wins - m$row_wins
    m$WinRate <- m$column_wins / (m$column_wins + m$row_wins)
    m$WinRate[is.nan(m$WinRate)] <- NA_real_
    dominance[[setting_name]] <- data.frame(setting = setting_name, row = m$method.row,
        column = m$method.col, m[, c("paired", "column_wins", "row_wins", "ties")])
    m$method.col <- factor(m$method.col, levels = rev(levels(z$method)))
    p <- ggplot(m, aes(method.col, method.row, fill = WinRate)) +
        geom_tile(colour = "white") +
        geom_text(aes(label = ifelse(is.na(WinRate), "", round(WinRate, 2)),
                      colour = !is.na(WinRate) & (WinRate > .82 | WinRate < .14)), size = 4.1) +
        scale_colour_manual(values = c("black", "white"), guide = "none") +
        scale_fill_gradient2(low = "firebrick", mid = "white", high = "darkgreen",
                             midpoint = .5, na.value = "grey90", limits = c(0, 1),
                             name = "Win rate") +
        scale_x_discrete(expand = c(0, 0), labels = variant_labels) + scale_y_discrete(expand = c(0, 0), labels = variant_labels) +
        theme_minimal(base_size = 13) + labs(x = NULL, y = NULL) +
        theme(panel.grid = element_blank(), axis.text = element_text(colour = "grey20"),
              axis.text.x = element_text(angle = 45, hjust = 1), legend.title = element_text(size = 11),
              legend.text = element_text(size = 10), legend.key.width = grid::unit(9, "pt"),
              legend.margin = margin(0, 0, 0, 0), legend.box.spacing = grid::unit(5, "pt"))
    saveplot(p, paste0(setting_name, "_heatmap"))
}
dom <- do.call(rbind, dominance)
write.csv(subset(dom, row != column), file.path(results, "paired_wins.csv"), row.names = FALSE)

for (sim in c("S1", "S2")) {
    z <- subset(dat, startsWith(setting, sim) & method %in% methods[1:2] & setting != "S1_noisy")
    variant <- c(S1_clean = "regular", S1_irregular = "irregular", S1_subject_curve = "shared curve",
                 S2_regular = "regular", S2_irregular = "irregular")
    labels <- paste0(z$method, " (", variant[z$setting], ")")
    z$row <- factor(labels, levels = rev(unique(labels[order(match(z$setting, names(variant)),
                                                                 match(z$method, methods))])))
    p <- violins(ggplot(z, aes(row, ARI, fill = method))) +
        scale_fill_manual(values = c("RankWalk_MV" = "#777777", "RankWalk_SV" = "#bababa")) +
        coord_flip(ylim = c(.35, 1)) + labs(x = NULL)
    saveplot(p, paste0(sim, "_sampling"), 6.4, 4.65)
}

# Show the same number of individual paths from each simulated group.
for (s in c("S1_clean", "S2_regular")) {
    z <- read.csv(unz("evaluation/2026-11-09/benchmark_inputs.zip", paste0("data/", s, "_01.csv")))
    means <- aggregate(y ~ cluster + outcome + time, z, mean)
    ids <- unlist(lapply(split(z$subject, z$cluster), function(x) head(unique(x), 5)))
    p <- ggplot(subset(z, subject %in% ids), aes(time, y)) +
        geom_line(aes(group = subject), colour = "grey66", alpha = .32, linewidth = .42) +
        geom_line(data = means, aes(colour = factor(cluster)), linewidth = 1.2) +
        facet_wrap(~outcome, ncol = 3, scales = "free_y") + theme_minimal(base_size = 13) +
        labs(x = "Time", y = "Value", colour = "Group") +
        theme(legend.position = "inside", legend.position.inside = c(.845, .22),
              legend.background = element_rect(fill = "white", colour = NA))
    saveplot(p, paste0(s, "_means"), 6.4, 4.65)
}
