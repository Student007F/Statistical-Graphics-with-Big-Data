# ============================================================
# CHIPMUNK - Project 3 (R Shiny)
# ============================================================

library(shiny)
library(bslib)
library(png)
library(dplyr)
library(ggplot2)
library(plotly)
library(jpeg)

IMAGE_SIDE <- 64L
PIXEL_COUNT <- IMAGE_SIDE * IMAGE_SIDE
NEIGHBORS <- 5L
MAX_PCS <- 100L

DATA_DIR <- "data"
CATALOGUE_DIR <- file.path(DATA_DIR, "shoes")
CATALOGUE_CSV <- file.path(DATA_DIR, "shoes_meta.csv")
CACHE_DIR <- file.path("generated", "cache")
CACHE_FILE <- file.path(CACHE_DIR, "pca_cache.rds")
LOO_FILE <- file.path(CACHE_DIR, "loo_accuracy.rds")
LYRICS_FILE <- file.path(DATA_DIR, "kpop_lyrics_counts.csv")

dir.create(CACHE_DIR, recursive = TRUE, showWarnings = FALSE)

# 1. SHOE CATALOGUE & PCA ------------------------------------
shoes_meta <- read.csv(CATALOGUE_CSV, stringsAsFactors = FALSE)
shoes_meta$id <- as.integer(shoes_meta$id)
shoes_meta$category <- trimws(as.character(shoes_meta$category))
catalogue_paths <- file.path(CATALOGUE_DIR, sprintf("%04d.png", shoes_meta$id))

category_levels <- sort(unique(shoes_meta$category))
category_colors <- setNames(
  grDevices::hcl.colors(length(category_levels), palette = "Dark 3"),
  category_levels
)

# Colored pill for a category name (HTML), in the same color as the score maps
cat_badge <- function(x) {
  sprintf('<span class="cat-badge" style="background:%s;">%s</span>', category_colors[x], x)
}

# Hover text for every catalogue shoe (used in the score maps)
shoe_hover <- paste0("ID: ", shoes_meta$id, "<br>Category: ", shoes_meta$category)

read_png_vector <- function(path) {
  img <- png::readPNG(path)
  if (length(dim(img)) == 3L) {
    img <- if (dim(img)[3] >= 3L) {
      0.2126 * img[, , 1] + 0.7152 * img[, , 2] + 0.0722 * img[, , 3]
    } else {
      img[, , 1]
    }
  }
  as.numeric(round(pmax(0, pmin(1, img)) * 255))
}

# Turn an uploaded photo (PNG or JPG) into the same 4,096 numbers as a catalogue shoe:
# grayscale, white background, square, 64 x 64, values 0-255.
image_to_vector <- function(path, name, flip = FALSE) {
  ext <- tolower(tools::file_ext(name))
  img <- if (ext %in% c("jpg", "jpeg")) jpeg::readJPEG(path) else png::readPNG(path)
  if (length(dim(img)) == 2L) img <- array(img, c(dim(img), 1L))
  ch <- dim(img)[3]
  gray <- if (ch >= 3L) 0.2126 * img[, , 1] + 0.7152 * img[, , 2] + 0.0722 * img[, , 3] else img[, , 1]
  if (ch == 2L || ch == 4L) {                     # transparent parts become white, like the catalogue
    alpha <- img[, , ch]
    gray <- gray * alpha + (1 - alpha)
  }
  
  # Pad to a square with white, so the shoe is not stretched
  h <- nrow(gray); w <- ncol(gray); side <- max(h, w)
  sq <- matrix(1, side, side)
  sq[(side - h) %/% 2 + seq_len(h), (side - w) %/% 2 + seq_len(w)] <- gray
  
  # Shrink to 64 x 64 by averaging blocks of pixels (or enlarge a tiny image)
  if (side >= IMAGE_SIDE) {
    grp <- ceiling(seq_len(side) * IMAGE_SIDE / side)
    n <- as.vector(table(grp))
    small <- rowsum(sq, grp) / n
    small <- t(rowsum(t(small), grp) / n)
  } else {
    idx <- ceiling(seq_len(IMAGE_SIDE) * side / IMAGE_SIDE)
    small <- sq[idx, idx]
  }
  if (flip) small <- small[, IMAGE_SIDE:1]       # mirror left-right
  as.numeric(round(pmax(0, pmin(1, small)) * 255))
}

# The PCA is computed once and saved; later runs (and the deployed app) just load it.
if (file.exists(CACHE_FILE)) {
  pca_data <- readRDS(CACHE_FILE)
} else {
  X <- t(vapply(catalogue_paths, read_png_vector, numeric(PIXEL_COUNT)))
  x_bar <- colMeans(X)
  centered <- sweep(X, 2, x_bar, "-")
  n_pcs <- min(MAX_PCS, nrow(X) - 1L, ncol(X))
  decomp <- svd(centered, nu = 0L, nv = n_pcs)
  loadings <- decomp$v[, seq_len(n_pcs), drop = FALSE]
  pca_data <- list(
    X = X,
    x_bar = x_bar,
    loadings = loadings,
    scores = centered %*% loadings,
    var_explained = 100 * decomp$d[seq_len(n_pcs)]^2 / sum(decomp$d^2)
  )
  saveRDS(pca_data, CACHE_FILE)
}

K_MAX <- ncol(pca_data$loadings)

# Each category's average shoe minus the overall average shoe (used in Explain PCA, tab 2)
cat_diff <- lapply(setNames(category_levels, category_levels), function(cat_name) {
  colMeans(pca_data$X[shoes_meta$category == cat_name, , drop = FALSE]) - pca_data$x_bar
})

# The two categories whose difference images are most alike (correlation of pixels)
cat_pairs <- combn(category_levels, 2)
cat_pair_r <- apply(cat_pairs, 2, function(pr) cor(cat_diff[[pr[1]]], cat_diff[[pr[2]]]))
MOST_ALIKE <- list(pair = cat_pairs[, which.max(cat_pair_r)], r = max(cat_pair_r))

# Leave-one-out accuracy: each catalogue shoe is classified by its 5 nearest
# other shoes, for every K from 1 to K_MAX.
compute_loo_accuracy <- function() {
  S <- pca_data$scores
  n <- nrow(S)
  truth <- as.integer(factor(shoes_meta$category, levels = category_levels))
  n_cat <- length(category_levels)
  D2 <- matrix(0, n, n)
  overall <- numeric(K_MAX)
  by_cat <- matrix(NA_real_, K_MAX, n_cat, dimnames = list(NULL, category_levels))
  
  for (k in seq_len(K_MAX)) {
    D2 <- D2 + outer(S[, k], S[, k], "-")^2   # add PC k to the squared distances
    diag(D2) <- Inf                            # a shoe cannot be its own neighbor
    
    predicted <- vapply(seq_len(n), function(i) {
      nbrs <- order(D2[i, ])[seq_len(NEIGHBORS)]
      classes <- truth[nbrs]
      counts <- tabulate(classes, nbins = n_cat)
      tied <- which(counts == max(counts))
      classes[which(classes %in% tied)[1]]
    }, integer(1))
    
    correct <- predicted == truth
    overall[k] <- mean(correct)
    by_cat[k, ] <- vapply(seq_len(n_cat), function(j) mean(correct[truth == j]), numeric(1))
  }
  
  list(K = seq_len(K_MAX), overall = overall, by_cat = by_cat)
}

# Slow to compute, so it is also computed once and saved.
if (file.exists(LOO_FILE)) {
  loo_result <- readRDS(LOO_FILE)
} else {
  loo_result <- compute_loo_accuracy()
  saveRDS(loo_result, LOO_FILE)
}
LOO_BEST_K <- which.max(loo_result$overall)

predict_category <- function(categories) {
  counts <- table(categories)
  tied <- names(counts)[counts == max(counts)]
  categories[which(categories %in% tied)[1]]
}

find_similar_shoes <- function(query_vector, K, exclude_id = NULL) {
  idx <- seq_len(K)
  V <- pca_data$loadings[, idx, drop = FALSE]
  q_scores <- as.numeric((query_vector - pca_data$x_bar) %*% V)
  cat_scores <- pca_data$scores[, idx, drop = FALSE]
  d2 <- rowSums(sweep(cat_scores, 2, q_scores, "-")^2)
  
  if (!is.null(exclude_id)) {
    ex <- match(as.integer(exclude_id), shoes_meta$id)
    if (!is.na(ex)) d2[ex] <- Inf
  }
  
  nearest <- order(d2)[seq_len(NEIGHBORS)]
  top5 <- data.frame(
    Rank = seq_len(NEIGHBORS),
    ID = shoes_meta$id[nearest],
    Category = shoes_meta$category[nearest],
    Distance = round(sqrt(d2[nearest]), 2)
  )
  list(
    best_id = top5$ID[1],
    top5 = top5,
    prediction = predict_category(top5$Category),
    query_scores = q_scores
  )
}

reconstruct_shoe <- function(vector, K) {
  V <- pca_data$loadings[, seq_len(K), drop = FALSE]
  q <- as.numeric((vector - pca_data$x_bar) %*% V)
  as.numeric(pca_data$x_bar + V %*% q)
}

plot_shoe <- function(vector, title = "", signed = FALSE, bottom = "", title_col = "black",
                      bound = NULL) {
  m <- matrix(as.numeric(vector), IMAGE_SIDE, IMAGE_SIDE)
  z <- t(m[IMAGE_SIDE:1L, , drop = FALSE])
  if (signed) {
    # bound fixes the color scale (to compare several images); default: this image's own range
    if (is.null(bound)) bound <- max(abs(vector))
    if (!is.finite(bound) || bound == 0) bound <- 1
    pal <- grDevices::colorRampPalette(c("#245A9C", "#FFFFFF", "#C64342"))(201)
    lims <- c(-bound, bound)
  } else {
    pal <- gray(seq(0, 1, length.out = 256))
    lims <- c(0, 255)
  }
  old <- par(mar = c(if (nzchar(bottom)) 2 else 0.5, 0.5, if (nzchar(title)) 2.5 else 0.5, 0.5))
  on.exit(par(old))
  image(
    seq_len(IMAGE_SIDE), seq_len(IMAGE_SIDE), z,
    col = pal, zlim = lims, axes = FALSE,
    xlab = "", ylab = "", asp = 1, main = title, col.main = title_col, useRaster = TRUE
  )
  if (nzchar(bottom)) mtext(bottom, side = 1, line = 0.6, cex = 0.9)
}

# Which PCs separate each category from all other shoes (Explain PCA, tabs 2 and 4).
# Two-sample |t|-statistic (Welch) on PC1-PC10, the eigenshoes that are easy to look at.
DISC_PCS <- min(10L, K_MAX)
pc_t_stats <- sapply(category_levels, function(cat_name) {
  is_cat <- shoes_meta$category == cat_name
  apply(pca_data$scores[, seq_len(DISC_PCS), drop = FALSE], 2, function(s) {
    abs(t.test(s[is_cat], s[!is_cat])$statistic)
  })
})
best_t_pcs <- sapply(category_levels, function(cat_name) order(pc_t_stats[, cat_name], decreasing = TRUE)[1:2])

# "Can we do better?" (Explain PCA, tab 4): leave-one-out accuracy of several ways of using the
# same PC scores, all at the best K. Slow, so it is computed once and saved.
METHODS_FILE <- file.path(CACHE_DIR, "methods_cache.rds")

# How much of each shoe's own detail (its difference from the average shoe) is lost when it is
# rebuilt from K PCs: sqrt(remaining squared difference / total squared difference).
# Rows = shoes, columns = K. Used in Shoe Search and Explain PCA tab 3.
detail_lost <- function(vector, K) {
  xc <- as.numeric(vector) - pca_data$x_bar
  s <- crossprod(pca_data$loadings[, seq_len(K), drop = FALSE], xc)
  sqrt(max(0, 1 - sum(s^2) / sum(xc^2)))
}
LOST_SHARE <- local({
  xc_sq <- rowSums(sweep(pca_data$X, 2, pca_data$x_bar)^2)
  m <- 1 - t(apply(pca_data$scores^2, 1, cumsum)) / xc_sq
  m[] <- sqrt(pmax(0, m))   # [] keeps the matrix shape
  m
})
LOST_BY_CAT <- sapply(category_levels, function(cat_name)
  colMeans(LOST_SHARE[shoes_meta$category == cat_name, , drop = FALSE]))   # K x category
LOST_EXAMPLES <- c(Boots = 1142L, Sandals = 116L)   # a typical boot, and a sandal that turns into a boot

compute_methods <- function(K = LOO_BEST_K) {
  S <- pca_data$scores[, seq_len(K), drop = FALSE]
  truth <- shoes_meta$category
  n <- nrow(S)
  sq_dist <- function(X) {                          # squared distances between all shoes
    sq <- rowSums(X^2)
    D <- outer(sq, sq, "+") - 2 * tcrossprod(X)
    diag(D) <- Inf                                  # a shoe cannot be its own neighbour
    D
  }
  knn_vote <- function(D, k = NEIGHBORS, weighted = FALSE) {
    vapply(seq_len(n), function(i) {
      nb <- order(D[i, ])[seq_len(k)]
      if (!weighted) return(predict_category(truth[nb]))
      w <- 1 / sqrt(pmax(D[i, nb], 1e-9))           # closer shoes count more
      s <- tapply(w, truth[nb], sum)
      names(s)[which.max(s)]
    }, character(1))
  }

  D_raw <- sq_dist(S)
  Z <- sweep(S, 2, apply(S, 2, sd), "/")            # every PC gets the same spread
  preds <- list()
  preds[["Current: 5 nearest shoes"]] <- knn_vote(D_raw)
  preds[["3 nearest shoes"]] <- knn_vote(D_raw, 3)
  preds[["9 nearest shoes"]] <- knn_vote(D_raw, 9)
  preds[["Closer shoes count more (9 shoes)"]] <- knn_vote(D_raw, 9, weighted = TRUE)
  preds[["Standardized PCs"]] <- knn_vote(sq_dist(Z))

  # 5-check: assume each category in turn, give its top 2 PCs (by |t|) 3 times the weight,
  # and pick the assumed category that gets the most votes from its own check
  runs <- lapply(setNames(category_levels, category_levels), function(cat_name) {
    w <- rep(1, K)
    top <- best_t_pcs[, cat_name]
    w[top[top <= K]] <- 3
    D <- sq_dist(sweep(Z, 2, sqrt(w), "*"))
    list(D = D, nb = t(apply(D, 1, function(d) order(d)[seq_len(NEIGHBORS)])))
  })
  current <- preds[[1]]
  preds[["Standardized + 5-check"]] <- vapply(seq_len(n), function(i) {
    votes <- vapply(category_levels, function(cn) sum(truth[runs[[cn]]$nb[i, ]] == cn), numeric(1))
    tied <- names(votes)[votes == max(votes)]
    if (length(tied) == 1L) return(tied)
    if (current[i] %in% tied) return(current[i])
    tied[which.min(vapply(tied, function(cn) min(runs[[cn]]$D[i, truth == cn]), numeric(1)))]
  }, character(1))

  # One-vs-rest: each category looks only at its own top 2 PCs
  share <- sapply(category_levels, function(cat_name) {
    top <- best_t_pcs[, cat_name]
    D <- sq_dist(Z[, top[top <= K], drop = FALSE])
    nb <- t(apply(D, 1, function(d) order(d)[seq_len(NEIGHBORS)]))
    rowMeans(matrix(truth[nb] == cat_name, n))
  })
  preds[["One-vs-rest (2 PCs per category)"]] <- category_levels[max.col(share, ties.method = "first")]

  acc <- t(vapply(preds, function(p) {
    c(Overall = mean(p == truth), vapply(category_levels, function(cn) mean(p[truth == cn] == cn), numeric(1)))
  }, numeric(1 + length(category_levels))))
  list(K = K, acc = acc)
}

methods_result <- if (file.exists(METHODS_FILE)) tryCatch(readRDS(METHODS_FILE), error = function(e) NULL) else NULL
# Recompute if the saved file is from another K or an older list of methods (e.g. one that still had LDA)
METHOD_NAMES <- c("Current: 5 nearest shoes", "3 nearest shoes", "9 nearest shoes", "Closer shoes count more (9 shoes)",
                  "Standardized PCs", "Standardized + 5-check", "One-vs-rest (2 PCs per category)")
if (is.null(methods_result) || methods_result$K != LOO_BEST_K ||
    !identical(rownames(methods_result$acc), METHOD_NAMES)) {
  methods_result <- compute_methods()
  saveRDS(methods_result, METHODS_FILE)
}

# Short descriptions of the methods (shown in tab 4)
METHOD_GROUPS <- c(
  "Current: 5 nearest shoes" = "Current method",
  "3 nearest shoes" = "Change the vote",
  "9 nearest shoes" = "Change the vote",
  "Closer shoes count more (9 shoes)" = "Change the vote",
  "Standardized PCs" = "Listen to the small PCs",
  "Standardized + 5-check" = "Listen to the small PCs",
  "One-vs-rest (2 PCs per category)" = "Use only each category's best PCs"
)


# 2. K-POP LYRICS DATA (DATA 1) ------------------------------
LYRICS_RULE_COLS <- c(main = "pct_main", sub_1 = "pct_sub_1", sub_2 = "pct_sub_2")
LYRICS_RULE_CHOICES <- c(
  "Main: all English words" = "main",
  "Sub 1: exclude English fillers (ad-libs)" = "sub_1",
  "Sub 2: repeated words count once per song" = "sub_2"
)

lyrics_data <- read.csv(LYRICS_FILE, stringsAsFactors = FALSE, check.names = FALSE)
lyrics_data$year <- suppressWarnings(as.integer(lyrics_data$year))
for (col in unname(LYRICS_RULE_COLS)) {
  vals <- suppressWarnings(as.numeric(gsub("%", "", as.character(lyrics_data[[col]]), fixed = TRUE)))
  vals[!is.finite(vals) | vals < 0 | vals > 100] <- NA_real_
  lyrics_data[[col]] <- vals
}
flags <- tolower(trimws(as.character(lyrics_data$is_hive)))
lyrics_data$is_hive <- ifelse(
  flags %in% c("true", "1", "yes"), "true",
  ifelse(flags %in% c("false", "0", "no"), "false", NA_character_)
)
lyrics_data <- lyrics_data[!is.na(lyrics_data$year) & !is.na(lyrics_data$pct_main), ]

lyrics_first_year <- min(lyrics_data$year)
lyrics_last_year <- max(lyrics_data$year)

lyrics_make_long <- function(data, rules, split_groups = FALSE) {
  if (split_groups) {
    data <- data[!is.na(data$is_hive), , drop = FALSE]
    data$group <- ifelse(data$is_hive == "true", "HYBE", "Non-HYBE")
  } else {
    data$group <- "All songs"
  }
  long <- dplyr::bind_rows(lapply(rules, function(r) {
    piece <- data[!is.na(data[[LYRICS_RULE_COLS[[r]]]]), , drop = FALSE]
    piece$rule <- r
    piece$pct <- piece[[LYRICS_RULE_COLS[[r]]]]
    piece
  }))
  long$series <- if (length(rules) > 1L && split_groups) {
    paste(long$rule, long$group, sep = " / ")
  } else if (length(rules) > 1L) {
    long$rule
  } else {
    long$group
  }
  long$series <- factor(long$series, levels = unique(long$series))
  long
}

lyrics_plot_theme <- function() {
  ggplot2::theme_minimal(base_size = 12) +
    ggplot2::theme(
      panel.grid.minor = ggplot2::element_blank(),
      plot.title = ggplot2::element_text(face = "bold"),
      legend.position = "bottom"
    )
}

# 2B. INCHEON AIRPORT DATA (DATA 2) ---------------------------
# Made by prepare_data2_routes.R from airport_master_v2.csv: scheduled international
# passenger flights, one row = one airline x one destination airport x one month.
# passengers = paid + free (people who start or end their trip at Incheon), both directions.
ROUTES_FILE <- file.path(DATA_DIR, "incheon_routes_monthly.csv")
routes <- read.csv(ROUTES_FILE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")

T_LAST <- max(routes$t)                                   # June 2026
t_label <- function(t) sprintf("%s %d", month.abb[(t - 1) %% 12 + 1], 2018 + (t - 1) %/% 12)
MAX_GAP <- 2L        # a route stops when 2 or more months in a row have no passengers
D2_COMP_GROUPS <- c("Monopoly (1 airline)", "2-3 airlines", "4+ airlines")
D2_COMP_COLORS <- c("Monopoly (1 airline)" = "#2A9D8F", "2-3 airlines" = "#E9C46A",
                    "4+ airlines" = "#E76F51")

# Step 1: route spells. A spell = one unbroken period in which an airline flies to an airport.
route_spells <- routes %>%
  arrange(airline, airport, t) %>%
  group_by(airline, airport) %>%
  mutate(spell = cumsum(is.na(lag(t)) | t - lag(t) > MAX_GAP)) %>%
  group_by(airline, airport, airline_group, region, spell) %>%
  summarise(start = min(t), end = max(t),
            first3 = sum(passengers[t <= min(t) + 2]),
            .groups = "drop") %>%
  mutate(months = end - start + 1L,
         first3 = first3 / pmin(3L, months))          # average passengers per month, first 3 months

# Monthly passengers of each airport (all airlines) and of each region
airport_month <- routes %>% group_by(airport, t) %>% summarise(p = sum(passengers), .groups = "drop")
region_month  <- routes %>% group_by(region, t)  %>% summarise(p = sum(passengers), .groups = "drop")
airline_month <- routes %>% select(airline, airport, t, passengers)

window_sum <- function(df, months) sum(df$p[df$t %in% months])

# Step 2: entries. An airline flies to an airport for the first time (Jan 2024 - Jan 2026)
# where other airlines already fly. Incumbents = airlines with passengers in 10+ of the
# 12 months before the entry. Each window is compared with the same months one year
# earlier (removes the season) and divided by the change of the whole region (removes
# the market trend). 1.10 = the route grew 10% more than its region.
ENTRY_FROM <- (2024 - 2018) * 12 + 1                       # Jan 2024
entry_effect <- function(e) {
  t0 <- e$start
  ap_all <- airline_month[airline_month$airport == e$airport, ]
  before <- ap_all[ap_all$airline != e$airline & ap_all$t %in% (t0 - 12):(t0 - 1), ]
  inc <- names(which(table(before$airline) >= 10))
  if (length(inc) == 0) return(NULL)                      # nobody flew there before: not an entry
  post <- t0:(t0 + 5); last_year <- post - 12              # 6 months after vs same months a year before
  pre  <- (t0 - 6):(t0 - 1); pre_ly <- pre - 12            # 6 months before the entry
  inc_m <- data.frame(t = ap_all$t, p = ap_all$passengers)[ap_all$airline %in% inc, ]
  new_m <- data.frame(t = ap_all$t, p = ap_all$passengers)[ap_all$airline == e$airline, ]
  ap_m  <- airport_month[airport_month$airport == e$airport, ]
  rg_m  <- region_month[region_month$region == e$region, ]
  change <- function(df, now, then) window_sum(df, now) / window_sum(df, then)
  region_change <- change(rg_m, post, last_year)
  data.frame(
    airline = e$airline, airport = e$airport, region = e$region, start = t0,
    incumbents = length(inc),
    route_total = change(ap_m, post, last_year) / region_change,
    incumbents_change = change(inc_m, post, last_year) / region_change,
    before_entry = change(ap_m, pre, pre_ly) / change(rg_m, pre, pre_ly),
    new_share = window_sum(new_m, post) / window_sum(ap_m, post)
  )
}
entry_candidates <- route_spells %>% filter(spell == 1, start >= ENTRY_FROM, start + 5 <= T_LAST)
d2_entries <- bind_rows(lapply(seq_len(nrow(entry_candidates)),
                               function(i) entry_effect(entry_candidates[i, ]))) %>%
  mutate(competition = factor(case_when(incumbents == 1 ~ D2_COMP_GROUPS[1],
                                        incumbents <= 3 ~ D2_COMP_GROUPS[2],
                                        TRUE ~ D2_COMP_GROUPS[3]), levels = D2_COMP_GROUPS))

d2_entry_summary <- d2_entries %>%
  group_by(competition) %>%
  summarise(n = n(),
            route_total = median(route_total), incumbents = median(incumbents_change),
            before_entry = median(before_entry), new_share = median(new_share),
            .groups = "drop")

# Event study: every month from 6 before to 5 after the entry, compared with the same
# month a year earlier and divided by the region's change (median over entries)
d2_event <- bind_rows(lapply(seq_len(nrow(d2_entries)), function(i) {
  e <- d2_entries[i, ]
  ap_m <- airport_month %>% filter(airport == e$airport)
  rg_m <- region_month %>% filter(region == e$region)
  k <- -6:5
  val <- function(df, tt) { v <- df$p[match(tt, df$t)]; ifelse(is.na(v), 0, v) }
  data.frame(competition = e$competition, k = k,
             ratio = (val(ap_m, e$start + k) / val(ap_m, e$start + k - 12)) /
                     (val(rg_m, e$start + k) / val(rg_m, e$start + k - 12)))
})) %>%
  filter(is.finite(ratio)) %>%
  group_by(competition, k) %>%
  summarise(ratio = median(ratio), n = n(), .groups = "drop")

# Step 3: survival of routes that started (or restarted) from Mar 2023 to Jun 2024.
# Every one of them can be followed for at least 24 months.
SURV_FROM <- (2023 - 2018) * 12 + 3; SURV_TO <- (2024 - 2018) * 12 + 6
d2_new_routes <- route_spells %>%
  filter(start >= SURV_FROM, start <= SURV_TO) %>%
  mutate(lasted_12 = months >= 12)
D2_SURV_MONTHS <- 1:24
surv_curve <- function(df) vapply(D2_SURV_MONTHS, function(m) mean(df$months >= m), numeric(1))
d2_exits <- d2_new_routes %>% filter(!lasted_12)

# Route explorer: airports with an entry first, then all others (by passengers)
airport_region <- routes %>% group_by(airport, region) %>%
  summarise(p = sum(passengers), .groups = "drop") %>% arrange(desc(p))
airport_label <- function(a) sprintf("%s · %s", a, airport_region$region[match(a, airport_region$airport)])
entry_airports <- unique(d2_entries$airport[order(d2_entries$competition, -d2_entries$route_total)])
other_airports <- setdiff(airport_region$airport, entry_airports)
D2_AIRPORT_CHOICES <- list(
  "New airline arrived (2024–2026)" = setNames(entry_airports, airport_label(entry_airports)),
  "All other airports" = setNames(other_airports, airport_label(other_airports))
)
D2_DEFAULT_AIRPORT <- "TAK"     # Takamatsu: Jin Air joined Air Seoul in Jul 2024 (+40%, the monopoly median)

pct_change <- function(x) sprintf("%+.0f%%", 100 * (x - 1))

# Explain PCA building blocks: question -> answer -> graph + "what this shows" -> what we learned
xp_question <- function(text) div(class = "xp-question", text)
xp_answer   <- function(...) div(class = "xp-answer", ...)
xp_reading  <- function(...) div(class = "xp-reading", span(class = "xp-label", "What this graph shows"), ...)
xp_learned  <- function(...) div(class = "xp-learned", span(class = "xp-label", "What we learned"), ...)

# 3. USER INTERFACE ------------------------------------------
ui <- page_navbar(
  title = "Chipmunk",
  theme = bs_theme(
    version = 5, bootswatch = "flatly",
    primary = "#2A9D8F", success = "#2A9D8F", danger = "#E76F51", info = "#457B9D",
    base_font = font_collection("Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"),
    heading_font = font_collection("Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif")
  ),
  fillable = FALSE,
  header = tags$head(tags$style(HTML("
    .shoe-caption { color: #576574; font-size: 0.93rem; }
    .pca-color-legend { display: grid; gap: 6px; margin: 4px 0 8px; font-size: 0.93rem; }
    .pca-swatch {
      display: inline-block; width: 14px; height: 14px; margin-right: 6px;
      border: 1px solid #b8c4cc; border-radius: 3px; vertical-align: -2px;
    }
    .d1-plot-wrap { position: relative; }
    .d1-plot-tooltip {
      position: absolute; z-index: 10; pointer-events: none;
      transform: translate(-50%, calc(-100% - 12px));
      background: rgba(44, 62, 80, 0.94); color: #fff;
      padding: 6px 10px; border-radius: 6px;
      font-size: 0.85rem; white-space: nowrap;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
    }
    .d1-method-details {
      margin-top: 14px; padding: 14px;
      border: 1px solid #dce6ed; border-radius: 10px;
    }
    .d1-method-details summary { cursor: pointer; font-weight: 650; }
    .d1-method-details p { margin-top: 12px; }
    .d1-method-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
      gap: 12px; margin-top: 14px;
    }
    .d1-method-grid > div { padding: 12px; background: #f7fafc; border-radius: 8px; }
    .d1-example-table { margin-top: 12px; }
    .pca-flow {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px; margin: 10px 0;
    }
    .pca-flow > div {
      padding: 10px 12px; background: #f7fafc; border-left: 4px solid #18BC9C;
      border-radius: 8px; font-size: 0.92rem;
    }
    .pca-flow .step-tag { display: block; color: #18BC9C; font-weight: 700; font-size: 0.8rem; }

    /* PCA tab only: the control panel stays on screen while the page scrolls.
       Applied on wide screens only; on narrow screens bslib moves the sidebar on top. */
    @media (min-width: 992px) {
      .pca-layout .bslib-sidebar-layout { overflow: visible; }
      .pca-layout .bslib-sidebar-layout > .sidebar {
        position: sticky; top: 1rem; align-self: start;
        max-height: calc(100vh - 2rem); overflow-y: auto;
      }
    }

    /* Softer look: light page background, white rounded cards with a soft shadow */
    body { background: #F4F7FA; }
    .card {
      border: none; border-radius: 14px;
      box-shadow: 0 2px 10px rgba(38, 70, 83, 0.08);
    }
    .card-header {
      background: #FFFFFF; font-weight: 650;
      border-bottom: 1px solid #E6EEF2; border-left: 5px solid var(--bs-primary);
      border-top-left-radius: 14px !important;
    }
    .bslib-sidebar-layout > .sidebar { background: #FFFFFF; }
    .navbar .nav-link { color: rgba(255, 255, 255, 0.85) !important; }
    .navbar .nav-link.active { color: #FFFFFF !important; font-weight: 700;
                               border-bottom: 3px solid #FFFFFF; }
    .bslib-value-box .value-box-title { font-size: 0.9rem; opacity: 0.9; }
    .bslib-value-box .value-box-value { font-size: 1.8rem; }

    /* Category badges in the same colors as the score maps */
    /* Explain PCA: question, answer, graph reading and lesson boxes */
    .xp-question { color: #576574; font-size: 0.85rem; font-weight: 700; text-transform: uppercase;
                   letter-spacing: 0.05em; margin: 4px 0 2px; }
    .xp-answer { background: #E8F5F3; border-left: 6px solid #2A9D8F; border-radius: 10px;
                 padding: 14px 18px; margin: 6px 0 18px; font-size: 1.15rem; font-weight: 650; color: #264653; }
    .xp-reading { background: #F7FAFC; border: 1px solid #DCE6ED; border-radius: 10px;
                  padding: 12px 16px; margin: 8px 0 22px; }
    .xp-learned { background: #FFF6E0; border-left: 6px solid #E9C46A; border-radius: 10px;
                  padding: 14px 18px; margin-top: 8px; font-size: 1.05rem; color: #264653; }
    .xp-label { display: block; font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
                letter-spacing: 0.06em; margin-bottom: 6px; }
    .xp-reading .xp-label { color: #457B9D; }
    .xp-learned .xp-label { color: #B07D00; }
    .xp-reading ul, .xp-learned ul { margin-bottom: 0; padding-left: 1.2rem; }
    .xp-findings { font-size: 1.08rem; color: #264653; margin: 4px 0 0; padding-left: 1.4rem; }
    .xp-findings li { margin-bottom: 6px; }
    .xp-legend { font-size: 0.9rem; color: #576574; margin-bottom: 6px; }

    .d2-headline { font-size: 1.15rem; font-weight: 650; color: #264653; margin: 6px 0 4px; }

    .cat-badge {
      display: inline-block; padding: 2px 10px; border-radius: 999px;
      color: #FFFFFF; font-size: 0.85rem; font-weight: 600;
    }
  "))),
  
  # TAB 1: PCA
  nav_panel(
    "PCA",
    div(
      class = "pca-layout",   # used by the sticky-sidebar CSS above
      layout_sidebar(
        fillable = FALSE,
        sidebar = sidebar(
          title = "PCA Controls", width = 300,
          numericInput("cat_id",
                       sprintf("Catalogue ID (%d–%d)", min(shoes_meta$id), max(shoes_meta$id)),
                       value = shoes_meta$id[1],
                       min = min(shoes_meta$id), max = max(shoes_meta$id), step = 1),
          sliderInput("K", "Number of Principal Components (K)",
                      min = 1, max = K_MAX, value = min(20L, K_MAX), step = 1),
          actionButton("use_best_k", sprintf("Use best K (K = %d)", LOO_BEST_K),
                       class = "btn-primary btn-sm"),
          p(class = "shoe-caption", style = "margin-top: 6px;",
            "Best K = the K with the highest leave-one-out accuracy (Explain PCA → tab 3)."),
          hr(),
          p(strong("Try a tied vote")),
          p(class = "shoe-caption",
            "At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K is set to 20) and see how the tie is broken under the Top 5 table."),
          div(
            actionButton("tie_26", "ID 26", class = "btn-outline-primary btn-sm"),
            actionButton("tie_43", "ID 43", class = "btn-outline-primary btn-sm"),
            actionButton("tie_575", "ID 575", class = "btn-outline-primary btn-sm"),
            actionButton("tie_2", "ID 2", class = "btn-outline-primary btn-sm")
          ),
          p(class = "shoe-caption",
            "ID 575 and ID 2: the nearest shoe's category loses because it has only 1 vote (ID 2 ends up wrong).")
        ),
        navset_tab(
          id = "pca_tabs",
          nav_panel(
            "Shoe Search",
            card(
              card_header("Search Results and Prediction"),
              div(class = "shoe-caption", style = "margin-bottom: 4px;",
                  strong("Category colors: "),
                  HTML(paste(cat_badge(category_levels), collapse = " "))),
              uiOutput("prediction"),
              hr(),
              layout_columns(
                col_widths = c(5, 7),
                card(card_header("Best Match"), plotOutput("best_match", height = "260px")),
                card(card_header("Top 5 Similar Shoes"), tableOutput("top5"), uiOutput("vote_breakdown"))
              ),
              h4("Top 5 Nearest Neighbors"),
              plotOutput("top5_gallery", height = "260px"),
              p(class = "shoe-caption",
                "Distance = Euclidean distance to the selected shoe using its first K PC scores (smaller = more similar)."),
              tags$details(
                class = "d1-method-details",
                tags$summary("How are the distance and the predicted category decided?"),
                p(strong("1. Distance: "),
                  "Every shoe is turned into K numbers (its PC scores). The distance between the selected shoe (q) and a catalogue shoe (s) is the straight-line (Euclidean) distance between their K scores:"),
                img(src = "distance.jpg", alt = "Euclidean distance formula",
                    style = "max-width: 100%; height: auto; display: block; margin: 8px 0;"),
                p("A smaller distance means a more similar shoe. The selected shoe itself is left out, so it cannot match itself. Because only the first K scores are used, the distances and even the ranking can change when you move the K slider."),
                p(strong("2. Majority vote: "),
                  "The 5 nearest shoes each vote for their own category, and the category with the most votes is the prediction."),
                p(strong("3. Tie-break: "),
                  "If two categories get the same number of votes, the one whose shoe appears first in the ranking (i.e., the closest shoe) wins."),
                tags$table(
                  class = "table table-sm table-striped d1-example-table",
                  tags$thead(tags$tr(tags$th("Top 5 categories (rank 1 → 5)"), tags$th("Votes"), tags$th("Prediction"))),
                  tags$tbody(
                    tags$tr(tags$td("Shoes, Shoes, Slippers, Boots, Boots"),
                            tags$td("Shoes 2 · Boots 2 · Slippers 1"),
                            tags$td("Shoes (tied with Boots, but Shoes is at rank 1)")),
                    tags$tr(tags$td("Slippers, Boots, Shoes, Shoes, Boots"),
                            tags$td("Boots 2 · Shoes 2 · Slippers 1"),
                            tags$td("Boots (first tied shoe is at rank 2; Slippers is closest but has only 1 vote)"))
                  )
                ),
                p(class = "shoe-caption", "Illustrative examples. For real tied votes, click ID 26 or ID 43 under 'Try a tied vote' in the sidebar.")
              ),
              hr(),
              h4("PCA Image Comparison"),
              layout_columns(
                col_widths = c(4, 4, 4),
                card(card_header("Selected Shoe"), plotOutput("original_shoe", height = "220px")),
                card(card_header("Average Shoe"), plotOutput("average_shoe", height = "220px")),
                card(card_header("PCA Reconstruction"), plotOutput("reconstructed_shoe", height = "220px"))
              ),
              div(
                class = "d1-method-grid",
                div(strong("Selected Shoe"),
                    p("The chosen catalogue photo, stored as a 64 × 64 grayscale image: 4,096 numbers from 0 (black) to 255 (white). This shoe itself is excluded from the search results.")),
                div(strong("Average Shoe"),
                    p("The pixel-by-pixel average of all catalogue photos. Sharp areas are where most shoes look alike; blurry areas are where they differ. Every shoe is described by how it differs from this image.")),
                div(strong("PCA Reconstruction"),
                    p(HTML("The selected shoe rebuilt from only K numbers: Average + score<sub>1</sub> × PC<sub>1</sub> + … + score<sub>K</sub> × PC<sub>K</sub>. Fine details are lost when K is small.")),
                    p(strong(textOutput("recon_caption", inline = TRUE))),
                    p("Shoe Search measures distances using these same K numbers, so details missing here are also ignored by the search."))
              ),
              tags$details(
                class = "d1-method-details",
                tags$summary("What do these three images show?"),
                p(strong("How the app sees a shoe: "),
                  "Selected − Average = how this shoe differs from a typical shoe → that difference is compressed into K numbers (PC scores) → Average + those K numbers = Reconstruction."),
                tags$ol(
                  tags$li(strong("Selected − Average: "),
                          "Subtracting the Average Shoe from the Selected Shoe leaves only what makes this shoe different from a typical shoe, for example a higher ankle or a darker sole."),
                  tags$li(strong("Compressed into K numbers: "),
                          "From the whole catalogue, PCA has learned the most common patterns of difference between shoes (the principal components). Each PC score says how strongly one of these patterns appears in this shoe, so K numbers replace 4,096 pixels."),
                  tags$li(strong("Average + those K numbers: "),
                          "Starting from the Average Shoe and adding each pattern in the amount given by its score rebuilds the shoe. The closer the Reconstruction looks to the original, the better the K numbers describe the shoe.")
                )
              ),
            )
          ),
          nav_panel(
            "Explain PCA",
            card(
              card_header("Explain PCA | What PCA learns about shoes, and where it fails"),
              p(class = "xp-question", "Key findings"),
              uiOutput("xp_findings"),
              p(class = "shoe-caption",
                "Each tab below answers one question: a short answer, the graphs that support it, and what we learned. ",
                "The selected shoe and the K slider in the sidebar still apply.")
            ),
            navset_pill(
              id = "explain_tabs",
              
              # ---- Tab 1 ------------------------------------------------
              nav_panel(
                "1. What does PCA look at?",
                card(
                  xp_question("Question: PCA turns 4,096 pixels into a few patterns. What are those patterns?"),
                  xp_answer(textOutput("xp_answer1", inline = TRUE)),
                  
                  h5("The average shoe"),
                  layout_columns(
                    col_widths = c(4, 8),
                    plotOutput("pca_step1", height = "240px"),
                    xp_reading(
                      tags$ul(
                        tags$li(strong("Sharp sole and toe: "), "almost every catalogue shoe has them in the same place."),
                        tags$li(strong("Blurry area above the ankle: "), "this is where shoes differ most, because some shoes have a tall shaft and most do not.")
                      )
                    )
                  ),
                  
                  h5("The four biggest patterns (eigenshoes)"),
                  div(class = "xp-legend",
                      span(class = "pca-swatch", style = "background:#C64342;"), "red and ",
                      span(class = "pca-swatch", style = "background:#245A9C;"),
                      "blue areas change in opposite directions; white areas barely matter. The % is the share of all pixel variation."),
                  plotOutput("xp_eigenshoes", height = "240px"),
                  xp_reading(
                    tags$ul(
                      tags$li(strong("PC1 (brightness): "), "one color over the whole shoe, so the biggest difference between photos is how dark or bright the shoe is overall."),
                      tags$li(strong("PC2 (shaft height): "), "the ankle and shaft against the toe and heel, so a tall-shafted shoe sits at one end and a low shoe at the other."),
                      tags$li(strong("PC3, PC4: "), "smaller contrasts between parts of the shoe. Details such as straps or open toes are too small to appear among the biggest patterns.")
                    )
                  ),
                  
                  xp_learned(
                    "PCA does not know the categories. It ranks patterns by how much they vary across photos, so its biggest patterns are brightness and shaft height. ",
                    strong("Whether a pattern helps to tell categories apart is a different question:"), " tab 2 answers it."
                  )
                )
              ),
              
              # ---- Tab 2 ------------------------------------------------
              nav_panel(
                "2. Which shoes can it tell apart?",
                card(
                  xp_question("Question: using these patterns, which categories are recognised well, and why?"),
                  xp_answer(textOutput("xp_answer2", inline = TRUE)),
                  
                  h5("Each category on the two biggest patterns (PC1 and PC2)"),
                  plotlyOutput("xp_map", height = "720px"),
                  xp_reading(
                    tags$ul(
                      tags$li("Each panel colors one category; all other shoes are gray. The panel title is that category's accuracy at the current K."),
                      tags$li(strong("Boots "), "sit in the upper part (high PC2 = tall shaft), mostly apart from the gray cloud."),
                      tags$li(strong("Sandals, slippers and shoes "), "all sit in the lower part and overlap each other, so PC1 and PC2 cannot separate them."),
                      tags$li("Black diamond = the selected shoe, red circles = its Top 5 matches. Hover over a dot to see its ID.")
                    )
                  ),
                  
                  h5("How each category differs from the average shoe"),
                  plotOutput("xp_cat_diff", height = "250px"),
                  xp_reading(
                    tags$ul(
                      tags$li("Each image = the average shoe of one category minus the average of all shoes, on the same color scale (red = brighter, blue = darker than average)."),
                      tags$li(strong("Boots "), "show strong colors around the ankle and shaft: one clear feature marks them out."),
                      tags$li(textOutput("xp_alike_text", inline = TRUE)),
                      tags$li(textOutput("xp_diff_size_text", inline = TRUE))
                    )
                  ),
                  
                  h5("So which PCs do separate each category?"),
                  plotlyOutput("xp_t_plot", height = "440px"),
                  xp_reading(
                    tags$ul(
                      tags$li("Each panel compares one category with all other shoes on PC1–PC10. A taller bar (larger |t|) means the category sits further from the other shoes on that PC. Green = that category's top 2 PCs (value on top)."),
                      tags$li(strong("All four panels use the same scale, "), "so the bars can be compared between categories."),
                      uiOutput("xp_t_text", inline = TRUE)
                    )
                  ),
                  
                  h5("Where the wrong predictions go (confusion matrix)"),
                  plotlyOutput("xp_confusion", height = "380px"),
                  xp_reading(
                    p("Rows = real category, columns = predicted category, using the 5 nearest neighbours at the current K (each shoe is left out of its own search). ",
                      "The diagonal is correct; darker cells off the diagonal show which categories are confused."),
                    uiOutput("xp_confusion_text")
                  ),
                  
                  xp_learned(
                    "Classification works when a category's defining feature is also one of PCA's biggest patterns: the shaft of a boot is PC2. ",
                    strong("When the difference is small and varies from shoe to shoe (sandal straps, slipper shapes),"),
                    " the categories overlap and the 5 nearest neighbours often vote for the wrong one, mostly in one direction: a sandal looks like a slipper with holes, but a slipper rarely looks like a sandal. ",
                    "Their differences live in smaller PCs (for example PC3 and PC6 for shoes), which is why many PCs are needed (tab 3) and why giving those PCs more weight helps a little (tab 4)."
                  )
                )
              ),
              
              # ---- Tab 3 ------------------------------------------------
              nav_panel(
                "3. How many PCs, and what is the limit?",
                card(
                  xp_question("Question: if some categories are hard, does adding more PCs help?"),
                  xp_answer(textOutput("xp_answer3", inline = TRUE)),
                  
                  h5("Accuracy for each category as K grows"),
                  plotlyOutput("xp_accuracy", height = "420px"),
                  xp_reading(
                    p("Each line is the leave-one-out accuracy for K = 1 to ", K_MAX, " (computed once in advance). Hover to see exact values; click a legend item to hide a line."),
                    uiOutput("xp_accuracy_text")
                  ),
                  
                  h5("The selected shoe rebuilt from K patterns"),
                  plotOutput("pca_step6", height = "300px"),
                  xp_reading(
                    tags$ul(
                      tags$li("Small K keeps only the silhouette; details come back as K grows. The % under each image is how much of all pixel variation those K patterns keep."),
                      tags$li("The pictures keep improving after the best K, but accuracy (above) does not: most added details differ between individual shoes, not between categories.")
                    )
                  ),

                  h5("What PCA throws away: sandals lose the most"),
                  layout_columns(
                    col_widths = c(5, 7),
                    plotlyOutput("xp_lost_plot", height = "300px"),
                    plotOutput("xp_lost_example", height = "300px")
                  ),
                  xp_reading(
                    tags$ul(
                      tags$li("Detail lost = how much of a shoe's difference from the average shoe is missing after it is rebuilt from K PCs (0% = perfect copy). The bars follow the K slider."),
                      uiOutput("xp_lost_text", inline = TRUE),
                      tags$li(strong("Sandal 116: "), "the open gaps between the straps are filled in, so the rebuilt sandal looks like a closed boot. Straps and holes are small and differ from sandal to sandal, so they are the first details PCA drops."),
                      tags$li("Shoe Search compares only these rebuilt versions, so a sandal without its holes is easily matched with slippers or shoes.")
                    )
                  ),
                  
                  xp_learned(
                    "More detail is not more useful information. After the best K, extra PCs mostly add details that differ from shoe to shoe, so they can even hurt a hard category. ",
                    "Sandals suffer most: their defining feature (open straps) is exactly the kind of detail PCA drops first. ",
                    strong("More PCs cannot fix this. Tab 4 tests whether a better way of using the PC scores can.")
                  )
                )
              ),
              # ---- Tab 4 ------------------------------------------------
              nav_panel(
                "4. Can we do better?",
                card(
                  xp_question("Question: the PC scores stay the same. Can a better way of using them fix the hard categories?"),
                  xp_answer(textOutput("xp_answer4", inline = TRUE)),

                  h5("The ideas we tried"),
                  tags$table(
                    class = "table table-sm d1-example-table",
                    tags$thead(tags$tr(tags$th("Idea"), tags$th("What we changed"), tags$th("Why we tried it"))),
                    tags$tbody(
                      tags$tr(tags$td(strong("Change the vote")),
                              tags$td("Ask 3 or 9 nearest shoes instead of 5, or let closer shoes count more."),
                              tags$td("Maybe 5 votes are too few or too many, and ties (2 : 2 : 1) are decided by a fixed rule.")),
                      tags$tr(tags$td(strong("Listen to the small PCs")),
                              tags$td("Divide each PC score by that PC's standard deviation, so 1 unit means '1 standard deviation away' on every PC. Like comparing people by height in cm and weight in tonnes: without rescaling, the measure with the bigger numbers decides alone."),
                              tags$td("PC1 and PC2 have the widest scores and decide most of the distance, but tab 2 shows that the other categories are separated by smaller PCs.")),
                      tags$tr(tags$td(strong("5-check")),
                              tags$td(sprintf("Classify each shoe 4 times, each time assuming one category and giving its top 2 PCs (by |t|) 3 times more weight. The assumed category that gets the most votes from its own check wins.")),
                              tags$td("Each category has its own best PCs (tab 2), so each check looks at the shoe the way that category is best recognised.")),
                      tags$tr(tags$td(strong("Use only each category's best PCs")),
                              tags$td("One-vs-rest: each category decides 'is it me?' using only its top 2 PCs."),
                              tags$td("If a category is defined by 2 PCs, maybe the other PCs only add noise."))
                    )
                  ),

                  div(class = "xp-reading", span(class = "xp-label", "How standardizing changes the distance: an example"),
                    p("Distance between two shoes = square root of (PC1 difference)² + (PC2 difference)² + … . Suppose shoes A and B differ by 1,000 on PC1 and by 500 on PC6:"),
                    tableOutput("xp_std_table"),
                    uiOutput("xp_std_text")
                  ),

                  h5("Where the 5-check weights come from: a t-test for each category"),
                  p("For every category we ran a t-test on each PC: does this category's average PC score differ from the average of all other shoes? A bigger |t| means the PC separates that category more clearly. The top 2 PCs of each category (the green bars in the tab 2 graph) are the ones the 5-check gives 3 times more weight:"),
                  layout_columns(
                    col_widths = c(6, 6),
                    tableOutput("xp_weight_table"),
                    div(class = "xp-reading", span(class = "xp-label", "How the t-test is used"),
                      tags$ul(
                        tags$li("t = (category average - average of the rest) / standard error, using Welch's t-test (the two groups may have different spreads)."),
                        tags$li("In tab 2 (same scale for every category), only the boots' PC2 is really tall. The best PCs of sandals, shoes and slippers are 2 to 3 times smaller, so even with 3 times the weight they change the result only a little."),
                        tags$li("In each check, the shoe is compared again with these 2 PCs counted 3 times; the category that most often wins its own check is the answer.")
                      )
                    )
                  ),

                  h5(sprintf("Leave-one-out accuracy of each idea (K = %d, the best K)", methods_result$K)),
                  radioButtons("xp_method_view", NULL, inline = TRUE,
                               choices = c("Overall", category_levels), selected = "Overall"),
                  plotlyOutput("xp_methods_plot", height = "440px"),
                  xp_reading(
                    tags$ul(
                      tags$li("Each bar is one idea; the dashed line is the current method. Teal = better than now, coral = worse. Choose a category above to see its accuracy only."),
                      uiOutput("xp_methods_text", inline = TRUE)
                    )
                  ),
                  tags$details(
                    class = "d1-method-details",
                    tags$summary("Show all numbers"),
                    tableOutput("xp_methods_table"),
                    p(class = "shoe-caption",
                      "Each shoe is classified without itself, like Step 7. The ideas were chosen and tested on the same 2,000 shoes, so small gains (1-2 percentage points) may not hold on new photos.")
                  ),

                  xp_learned(
                    "Using the scores better helps a little: giving the small PCs a voice is the only idea that clearly beats the current method. ",
                    "Changing the vote changes almost nothing, and using only 2 PCs per category loses too much information. ",
                    strong("Every idea stops below about 80%, and sandals stay near 60%."),
                    " The missing information (straps, colour, material) is not in the 64 × 64 grayscale photos, so the next step is better images ",
                    "(higher resolution, colour) or an image model, not another way of voting."
                  )
                )
              )
            )
          ),
          nav_panel(
            "Upload",
            card(
              card_header("Upload your own shoe photo"),
              p("Upload a photo and the app searches the catalogue for the 5 most similar shoes, exactly like Shoe Search: ",
                "the photo is turned into K PC scores (K from the sidebar) and the 5 nearest catalogue shoes vote on the category."),
              layout_columns(
                col_widths = c(5, 7),
                div(
                  fileInput("upload_file", "Choose a PNG or JPG image",
                            accept = c("image/png", "image/jpeg", ".png", ".jpg", ".jpeg")),
                  checkboxInput("upload_flip", "Flip left-right (if your shoe faces the other way)", FALSE),
                  p(class = "shoe-caption",
                    strong("For the best result: "),
                    "one shoe seen from the side, on a white or plain light background, filling most of the photo. ",
                    "The catalogue photos are like this, so other photos can match poorly.")
                ),
                uiOutput("upload_prediction")
              ),
              layout_columns(
                col_widths = c(6, 6),
                card(card_header("What the app sees (64 × 64 grayscale)"),
                     plotOutput("upload_processed", height = "240px")),
                card(card_header("Rebuilt from K PC scores"),
                     plotOutput("upload_recon", height = "240px"))
              ),
              h4("Top 5 Most Similar Catalogue Shoes"),
              plotOutput("upload_top5", height = "260px"),
              p(class = "shoe-caption",
                "Distance = Euclidean distance between the K PC scores of your photo and of each catalogue shoe (smaller = more similar).")
            )
          )
        )
      )
    )
  ),
  
  # TAB 2: DATA 1
  nav_panel(
    "Data 1",
    layout_sidebar(
      fillable = FALSE,
      sidebar = sidebar(
        title = "Data 1 Controls", width = 300,
        radioButtons("d1_view", "Select Analysis",
                     choices = c("Analysis 1", "Analysis 2"),
                     selected = "Analysis 1"),
        hr(),
        conditionalPanel(
          "input.d1_view == 'Analysis 1'",
          sliderInput("year_range", "Select Year Range",
                      min = lyrics_first_year, max = lyrics_last_year,
                      value = c(lyrics_first_year, lyrics_last_year),
                      step = 1, sep = ""),
          checkboxGroupInput("a_rules", "Counting Rules (one or more)",
                             choices = LYRICS_RULE_CHOICES, selected = "main"),
          checkboxInput("a_hive", "Split by HYBE / Non-HYBE", FALSE),
          checkboxInput("a_show_b", "Show detailed HYBE comparison", FALSE),
          conditionalPanel(
            "input.a_show_b",
            selectInput("hive_group", "Group for detailed comparison",
                        choices = c("Both groups" = "all", "HYBE" = "true",
                                    "Non-HYBE" = "false"),
                        selected = "all")
          ),
          p(class = "shoe-caption",
            "A song with an unknown HYBE affiliation is excluded when comparing groups.")
        ),
        conditionalPanel(
          "input.d1_view == 'Analysis 2'",
          sliderInput("c_thr", "Minimum English Share",
                      min = 10, max = 90, value = 50, step = 5, post = "%"),
          checkboxInput("c_hive", "Split by HYBE / Non-HYBE", FALSE),
          p(class = "shoe-caption",
            "Analysis 2 always uses the main counting rule and all available years.")
        )
      ),
      conditionalPanel(
        "input.d1_view == 'Analysis 1'",
        card(
          card_header("Analysis 1 | English in K-pop lyrics over time"),
          p("How has the proportion of English words in charted K-pop lyrics changed across years?"),
          tags$details(
            class = "d1-method-details",
            tags$summary("How are English percentages calculated?"),
            p("For each song, English share = English words / (Korean words + English words) × 100."),
            div(class = "d1-method-grid",
                div(strong("Main"), p("All English words, including fillers and repetitions.")),
                div(strong("Sub 1"), p("English ad-libs such as 'oh' and 'yeah' are excluded.")),
                div(strong("Sub 2"), p("Each distinct word is counted once per song."))
            ),
            p(strong("Illustrative example (not a dataset observation)")),
            tags$code("baby baby baby 사랑해 yeah yeah 사랑해"),
            tags$table(
              class = "table table-sm table-striped d1-example-table",
              tags$thead(tags$tr(tags$th("Rule"), tags$th("English"),
                                 tags$th("Korean"), tags$th("English share"))),
              tags$tbody(
                tags$tr(tags$td("Main"), tags$td("5"), tags$td("2"), tags$td("71.4%")),
                tags$tr(tags$td("Sub 1"), tags$td("3"), tags$td("2"), tags$td("60.0%")),
                tags$tr(tags$td("Sub 2"), tags$td("2"), tags$td("1"), tags$td("66.7%"))
              )
            )
          )
        ),
        card(card_header("Summary Statistics"), tableOutput("a_stats")),
        card(
          card_header("Average English Share by Year"),
          div(
            class = "d1-plot-wrap",
            plotOutput("year_plot", height = "400px",
                       click = "year_plot_click",
                       hover = hoverOpts("year_plot_hover", delay = 80,
                                         delayType = "debounce")),
            uiOutput("year_plot_tooltip")
          ),
          p(class = "shoe-caption",
            "Each point shows the unweighted mean of song-level English percentages for that year and selected group/rule. Hover over or tap a point to see its value.")
        ),
        card(
          card_header("Why It Matters and Next Analysis"),
          p(
            strong("Why it matters: "),
            "In these charted songs, the average English share rose from 12.2% in 2014 to 35.6% in 2025 (Main rule, all songs). The same rise appears under Sub 1 and Sub 2, so it is not just an effect of ad-libs or repeated words. This dataset describes lyric composition, not whether English lyrics cause greater popularity."
          ),
          p(strong("How This Helps Our Next Analysis: ")),
          p(
            strong("1. Pin Down When the Change Happens"), br(),
            "The yearly average stays between 11% and 20% through 2022, then rises to 25.3% (2023), 34.0% (2024) and 35.6% (2025). We will use 2022-2025 as the window in which to compare other data, such as search interest or tourist arrivals."
          ),
          p(
            strong("2. Test the HYBE-First Pattern"), br(),
            "In 2021, 4 of 7 HYBE songs (57.1%) were at least 50% English versus 8.7% of other songs; by 2025 the figures were 60.0% and 39.3%. HYBE has only 6-15 songs per year since 2018, so we will repeat this with each song counted once."
          )
        ),
        conditionalPanel(
          "input.a_show_b",
          card(
            card_header("HYBE vs Non-HYBE | Detailed Comparison"),
            p("Compare average English usage across the two company-affiliation groups within the selected year range."),
            tableOutput("hive_stats"),
            plotOutput("hive_plot", height = "360px"),
            p(class = "shoe-caption",
              "The selected year range and group in the control panel determine which songs appear here (using the main counting rule). These are descriptive differences, not evidence of a causal effect.")
          )
        )
      ),
      conditionalPanel(
        "input.d1_view == 'Analysis 2'",
        card(
          card_header("Analysis 2 | How many songs are English-centered?"),
          p("What proportion of charted K-pop songs reach or exceed a given minimum English lyric threshold across years?")
        ),
        card(card_header("Summary Statistics"), tableOutput("c_stats")),
        card(
          card_header("English-Centered Songs by Year"),
          plotOutput("c_plot", height = "400px"),
          p(class = "shoe-caption",
            "For each year, the percentage is the number of songs meeting the threshold divided by the number of songs with valid lyrics data in that year.")
        ),
        card(
          card_header("Why It Matters and Next Analysis"),
          p(
            strong("Why it matters: "),
            "At the 50% threshold, the share of English-centered songs rose from 12.0% in 2022 to 41.4% in 2025 (Main rule, all songs), so the rise in the average comes with a larger group of songs that are mostly English. Average English share alone does not reveal this, because it does not show how many sampled songs exceed a chosen threshold. The threshold-based percentage describes that proportion within the dataset, not all K-pop releases."
          ),
          p(
            strong("How this helps our next analysis: "),
            "The share of songs with at least 50% English rose from 12.0% in 2022 to 41.4% in 2025. In a later project, we plan to bring in other data, such as search interest or tourist arrivals, and check whether they change during the same 2022-2025 period. We would also add artist information, such as group or solo, to describe which artists make these English-centered songs."
          )
        )
      )
    )
  ),
  
  # TAB 3: DATA 2
  nav_panel(
    "Data 2",
    card(
      card_header("Data 2 | When a new airline arrives: does the market grow, or is it split?"),
      p("Monthly passenger records of Incheon International Airport by airline and destination airport (January 2018 – June 2026). ",
        "Many new routes opened after COVID. We ask what a new airline does to a route, and how long new routes last."),
      p(class = "xp-question", "Key findings"),
      uiOutput("d2_findings"),
      tags$details(
        class = "d1-method-details",
        tags$summary("About the data and the definitions"),
        tags$ul(
          tags$li(strong("Source: "), "airport_master_v2.csv (109,092 rows). ",
                  "prepare_data2_routes.R keeps scheduled international passenger flights and adds arrivals and departures together: ",
                  "data/incheon_routes_monthly.csv, one row = one airline, one destination airport, one month. ",
                  "Charter flights are left out because they fly for 1–2 months and would look like routes that open and close."),
          tags$li(strong("Passengers: "), "paid + free passengers, i.e. people who start or end their trip at Incheon (transfer passengers are left out)."),
          tags$li(strong("Route: "), "one airline flying to one destination airport. ",
                  sprintf("A route stops when %d or more months in a row have no passengers.", MAX_GAP)),
          tags$li(strong("New airline (entry): "), "an airline flies to an airport for the first time (January 2024 – January 2026) ",
                  "while other airlines already fly there. Airlines already there = airlines with passengers in at least 10 of the 12 months before."),
          tags$li(strong("Change, compared fairly: "), "each period is compared with the same months one year earlier (removes the season) ",
                  "and divided by the change of the whole region (removes the market trend). 1.00 = the route grew exactly like its region.")
        )
      )
    ),
    navset_pill(
      id = "d2_tabs",

      # ---- Tab 1 ------------------------------------------------
      nav_panel(
        "1. A new airline arrives",
        card(
          xp_question("Question: when a new airline starts flying a route, do more people fly, or do the airlines just share the same passengers?"),
          xp_answer(textOutput("d2_answer1", inline = TRUE)),

          h5("Passengers on the route, month by month around the entry"),
          checkboxGroupInput("d2_event_groups", NULL, inline = TRUE,
                             choices = D2_COMP_GROUPS, selected = D2_COMP_GROUPS),
          plotlyOutput("d2_event_plot", height = "400px"),
          xp_reading(
            tags$ul(
              tags$li("Month 0 = the new airline's first month. Each line is the median of all entries in that group; 1.0 = the route grew like its region."),
              tags$li(strong("Before the entry (left of the dashed line) "), "all three lines stay near or below 1.0: the routes were not already booming."),
              tags$li(uiOutput("d2_event_text", inline = TRUE))
            )
          ),

          h5("Six months after the entry: the whole route vs the airlines already there"),
          plotlyOutput("d2_effect_plot", height = "380px"),
          xp_reading(
            tags$ul(
              tags$li("Teal = change of all passengers on the route; gray = change of the airlines that were already flying there. Both are compared with the same months a year earlier and with the region."),
              uiOutput("d2_effect_text", inline = TRUE)
            )
          ),

          xp_learned(
            "Whether a new airline grows the market depends on how many airlines are already there. ",
            strong("On a route with one airline, a second airline brings new passengers; on a route with four or more, it mostly takes passengers from the others.")
          )
        )
      ),

      # ---- Tab 2 ------------------------------------------------
      nav_panel(
        "2. How long do new routes last?",
        card(
          xp_question("Question: when do new routes give up, and can the first months tell which ones will?"),
          xp_answer(textOutput("d2_answer2", inline = TRUE)),

          h5("Share of new routes still flying, by months since the start"),
          sliderInput("d2_threshold", "Passengers per month in the first 3 months (split the routes at)",
                      min = 500, max = 5000, value = 1600, step = 100, width = "100%"),
          plotlyOutput("d2_surv_plot", height = "400px"),
          xp_reading(
            tags$ul(
              tags$li(sprintf("%d routes that started or restarted from Mar 2023 to Jun 2024; each can be followed for at least 2 years. ", nrow(d2_new_routes)),
                      "A line drops when routes stop flying."),
              uiOutput("d2_surv_text", inline = TRUE),
              tags$li("Move the slider: above about 1,600 passengers a month, a higher bar hardly changes the survival of the upper group. Below it, survival falls fast.")
            )
          ),

          h5("When the routes that did not last 12 months stopped"),
          plotlyOutput("d2_exit_plot", height = "320px"),
          xp_reading(
            tags$ul(
              tags$li("Each bar = number of routes that stopped after that many months of flying."),
              tags$li(textOutput("d2_exit_text", inline = TRUE))
            )
          ),

          xp_learned(
            "The decision comes early: almost every route that fails is gone within 8 months. ",
            strong("The first 3 months already show which routes are at risk.")
          )
        )
      ),

      # ---- Tab 3 ------------------------------------------------
      nav_panel(
        "3. Route explorer",
        card(
          xp_question("Look at one destination: which airlines flew there, and when?"),
          selectInput("d2_airport", "Destination airport", choices = D2_AIRPORT_CHOICES,
                      selected = D2_DEFAULT_AIRPORT, width = "360px"),
          plotlyOutput("d2_route_plot", height = "380px"),
          xp_reading(
            tags$ul(
              tags$li("Each row is one airline; the color shows its passengers per month (white = no scheduled flights). Hover for the numbers."),
              tags$li("Airports at the top of the list had a new airline between January 2024 and January 2026; the table below shows the effect of each entry.")
            )
          ),
          tableOutput("d2_route_table")
        )
      )
    ),
    card(
      card_header("What this means and the limits"),
      tags$ul(
        tags$li(strong("For airlines: "), "a new route has the best chance where only 1–3 airlines fly. ",
                "Where 4 or more already fly, a new airline mostly takes passengers from the others, and its share stays small."),
        tags$li(strong("For airlines: "), "the first 3 months are an early warning. Routes below about 1,600 passengers a month survive a year only about half of the time."),
        tags$li(strong("Limits: "), sprintf("only %d monopoly entries, so the medians are shown and single routes can differ a lot (see tab 3). ", d2_entry_summary$n[1]),
                "There are no seat numbers, so 1,600 also depends on aircraft size and flights per week. ",
                "Only Incheon is covered, and the numbers change a little with the definitions above.")
      )
    )
  ),
  
  # TAB 4: AI
  nav_panel(
    "AI",
    card(
      card_header("Ethics Statement"),
      p("We understand the rules on data and AI use for this project, including following the license and privacy rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our own work may be academic misconduct. We certify that we have followed all of them. Any violation is our responsibility, and we agree to receive an F in this course if we have not."),
      p(strong("Signed: 박선우, 송현정, 한우영, 신유진, Florian Urthaler"))
    ),
    card(card_header("What AI Did and What We Did"), tableOutput("ai_table")),
    card(card_header("Reflections"), tableOutput("ai_reflection")),
    card(card_header("Contributions"), tableOutput("ai_contribution"))
  )
)

# 4. SERVER --------------------------------------------------
server <- function(input, output, session) {
  
  # PCA TAB
  query_data <- reactive({
    req(input$cat_id)
    idx <- match(as.integer(input$cat_id), shoes_meta$id)
    validate(need(!is.na(idx), "Catalogue ID not found."))
    list(
      row = idx,
      vector = as.numeric(pca_data$X[idx, ]),
      actual = shoes_meta$category[idx],
      id = shoes_meta$id[idx]
    )
  })
  
  shoe_search <- reactive({
    q <- query_data()
    find_similar_shoes(q$vector, input$K, exclude_id = q$id)
  })
  
  # Result boxes: predicted / actual in their category colors, result in green or red
  output$prediction <- renderUI({
    res <- shoe_search()
    actual <- query_data()$actual
    correct <- tolower(res$prediction) == tolower(actual)
    layout_columns(
      col_widths = c(3, 3, 3, 3), fill = FALSE,
      value_box(title = "Predicted category", value = res$prediction,
                theme = value_box_theme(bg = category_colors[[res$prediction]], fg = "#FFFFFF")),
      value_box(title = "Actual category", value = actual,
                theme = value_box_theme(bg = category_colors[[actual]], fg = "#FFFFFF")),
      value_box(title = "Result", value = if (correct) "Correct" else "Incorrect",
                theme = value_box_theme(bg = "#FFFFFF", fg = if (correct) "#2E9E5B" else "#D64545")),
      value_box(title = "Nearest distance", value = sprintf("%.1f", res$top5$Distance[1]),
                p(sprintf("ID %d at K = %d", res$best_id, input$K)),
                theme = value_box_theme(bg = "#FFFFFF", fg = "#264653"))
    )
  })
  
  # Top 5 table with category badges (HTML is allowed in this table)
  output$top5 <- renderTable({
    top5 <- shoe_search()$top5
    top5$Category <- cat_badge(top5$Category)
    top5
  }, striped = TRUE, bordered = TRUE, spacing = "s", sanitize.text.function = function(x) x)
  
  output$vote_breakdown <- renderUI({
    res <- shoe_search()
    cats <- res$top5$Category
    counts <- table(factor(cats, levels = unique(cats)))   # rank order of first appearance
    max_n <- max(counts)
    tied <- names(counts)[counts == max_n]
    vote_text <- HTML(paste(sprintf("%s %d", cat_badge(names(counts)), as.integer(counts)), collapse = " &nbsp; "))
    
    explain <- if (length(tied) > 1L) {
      sprintf("Tie between %s (%d votes each). %s is chosen because its closest shoe is at rank #%d, ahead of the other tied categories.",
              paste(tied, collapse = " and "), max_n, res$prediction, match(res$prediction, cats))
    } else {
      sprintf("%s has the most votes (%d of %d).", res$prediction, max_n, NEIGHBORS)
    }
    
    tagList(
      p(strong("Votes: "), vote_text),
      p(class = "shoe-caption", explain)
    )
  })
  
  load_tie_example <- function(id) {
    updateSliderInput(session, "K", value = 20)
    updateNumericInput(session, "cat_id", value = id)
    nav_select("pca_tabs", "Shoe Search")
  }
  observeEvent(input$tie_26, load_tie_example(26))
  observeEvent(input$tie_43, load_tie_example(43))
  observeEvent(input$tie_575, load_tie_example(575))
  observeEvent(input$tie_2, load_tie_example(2))
  observeEvent(input$use_best_k, updateSliderInput(session, "K", value = LOO_BEST_K))
  
  output$best_match <- renderPlot({
    id <- shoe_search()$best_id
    row <- match(id, shoes_meta$id)
    plot_shoe(pca_data$X[row, ], paste("Catalogue ID", id))
  })
  
  output$original_shoe <- renderPlot({
    plot_shoe(query_data()$vector)
  })
  
  output$average_shoe <- renderPlot({
    plot_shoe(pca_data$x_bar)
  })
  
  output$reconstructed_shoe <- renderPlot({
    plot_shoe(reconstruct_shoe(query_data()$vector, input$K))
  })
  
  output$recon_caption <- renderText({
    k <- input$K
    paste0(sprintf("K = %d keeps %.1f%% of the pixel variation across catalogue photos. ",
                   k, cumsum(pca_data$var_explained)[k]),
           sprintf("This shoe loses %.0f%% of its detail (its difference from the Average Shoe). ",
                   100 * detail_lost(query_data()$vector, k)),
           "Average loss: ",
           paste(sprintf("%s %.0f%%", category_levels, 100 * LOST_BY_CAT[k, ]), collapse = ", "), ".")
  })
  
  output$top5_gallery <- renderPlot({
    top5 <- shoe_search()$top5
    old <- par(mfrow = c(1, NEIGHBORS), mar = c(1, 1, 3, 1))
    on.exit(par(old))
    for (j in seq_len(NEIGHBORS)) {
      row <- match(top5$ID[j], shoes_meta$id)
      plot_shoe(pca_data$X[row, ], paste0("#", j, " ID ", top5$ID[j], "\n", top5$Category[j]),
                bottom = sprintf("Distance = %.2f", top5$Distance[j]))
    }
  })
  
  # --- UPLOAD TAB ---
  upload_vector <- reactive({
    req(input$upload_file)
    tryCatch(
      image_to_vector(input$upload_file$datapath, input$upload_file$name, isTRUE(input$upload_flip)),
      error = function(e) validate(need(FALSE, "Could not read this image. Please upload a PNG or JPG file."))
    )
  })
  
  upload_search <- reactive(find_similar_shoes(upload_vector(), input$K))   # no shoe to leave out
  
  output$upload_prediction <- renderUI({
    req(input$upload_file)
    res <- upload_search()
    counts <- table(factor(res$top5$Category, levels = unique(res$top5$Category)))
    tagList(
      layout_columns(
        col_widths = c(6, 6), fill = FALSE,
        value_box(title = "Predicted category", value = res$prediction,
                  theme = value_box_theme(bg = category_colors[[res$prediction]], fg = "#FFFFFF")),
        value_box(title = "Nearest distance", value = sprintf("%.1f", res$top5$Distance[1]),
                  p(sprintf("ID %d at K = %d", res$best_id, input$K)),
                  theme = value_box_theme(bg = "#FFFFFF", fg = "#264653"))
      ),
      p(strong("Votes: "),
        HTML(paste(sprintf("%s %d", cat_badge(names(counts)), as.integer(counts)), collapse = " &nbsp; ")))
    )
  })
  
  output$upload_processed <- renderPlot(plot_shoe(upload_vector()))
  
  output$upload_recon <- renderPlot(plot_shoe(reconstruct_shoe(upload_vector(), input$K)))
  
  output$upload_top5 <- renderPlot({
    top5 <- upload_search()$top5
    old <- par(mfrow = c(1, NEIGHBORS), mar = c(1, 1, 3, 1))
    on.exit(par(old))
    for (j in seq_len(NEIGHBORS)) {
      row <- match(top5$ID[j], shoes_meta$id)
      plot_shoe(pca_data$X[row, ], paste0("#", j, " ID ", top5$ID[j], "\n", top5$Category[j]),
                bottom = sprintf("Distance = %.2f", top5$Distance[j]))
    }
  })
  
  # --- EXPLAIN PCA ---
  best_acc <- loo_result$by_cat[LOO_BEST_K, ]                 # accuracy per category at the best K
  easiest <- names(which.max(best_acc))
  hardest <- names(which.min(best_acc))
  
  output$xp_findings <- renderUI({
    hard_curve <- loo_result$by_cat[, hardest]
    tags$ol(
      class = "xp-findings",
      tags$li(sprintf("PCA's two biggest patterns are overall brightness (PC1, %.0f%% of pixel variation) and shaft height (PC2, %.0f%%), not small details such as straps.",
                      pca_data$var_explained[1], pca_data$var_explained[2])),
      tags$li(sprintf("So %s are easy to recognise (%.0f%% correct) but %s are not (%.0f%%); overall accuracy is %.0f%% at the best K = %d.",
                      tolower(easiest), 100 * max(best_acc), tolower(hardest), 100 * min(best_acc),
                      100 * loo_result$overall[LOO_BEST_K], LOO_BEST_K)),
      tags$li(sprintf("Adding PCs does not fix this: %s accuracy peaks at %.0f%% (K = %d) and ends at %.0f%% (K = %d).",
                      tolower(hardest), 100 * max(hard_curve), which.max(hard_curve), 100 * hard_curve[K_MAX], K_MAX)),
      tags$li(sprintf("Better ways of using the PC scores help only a little: the best idea reaches %.0f%% (from %.0f%%), so the limit is in the 64 × 64 grayscale images.",
                      100 * max(methods_result$acc[, "Overall"]), 100 * methods_result$acc[1, "Overall"]))
    )
  })
  
  # Tab 1 ----------------------------------------------------------
  output$xp_answer1 <- renderText(sprintf(
    "The biggest patterns are overall brightness (PC1, %.0f%%) and shaft height (PC2, %.0f%%), not details like straps or open toes.",
    pca_data$var_explained[1], pca_data$var_explained[2]))
  
  output$pca_step1 <- renderPlot({
    plot_shoe(pca_data$x_bar, "Average shoe")
  })
  
  output$xp_eigenshoes <- renderPlot({
    old <- par(mfrow = c(1, 4), mar = c(1, 1, 3, 1))
    on.exit(par(old))
    for (k in 1:4) {
      plot_shoe(pca_data$loadings[, k], sprintf("PC%d (%.1f%%)", k, pca_data$var_explained[k]), signed = TRUE)
    }
  })
  
  # Tab 2 ----------------------------------------------------------
  output$xp_answer2 <- renderText(sprintf(
    "Only %s stand apart (%.0f%% correct at K = %d), because they are the only category marked by one big pattern: a tall shaft (PC2). The other categories share a low silhouette and overlap.",
    tolower(easiest), 100 * loo_result$by_cat[input$K, easiest], input$K))
  
  # Map: one panel per category on PC1 x PC2 (that category colored, all others gray)
  output$xp_map <- renderPlotly({
    top5 <- match(shoe_search()$top5$ID, shoes_meta$id)   # rows of the Top 5
    query_row <- query_data()$row                          # row of the selected shoe
    xy <- pca_data$scores[, 1:2]
    
    panels <- lapply(seq_along(category_levels), function(i) {
      cat_name <- category_levels[i]
      is_cat <- shoes_meta$category == cat_name
      first <- i == 1                                      # show shared legend entries once
      title <- sprintf("<b>%s</b>: %.0f%% correct at K = %d",
                       cat_name, 100 * loo_result$by_cat[input$K, cat_name], input$K)
      
      plot_ly() %>%
        add_markers(x = xy[!is_cat, 1], y = xy[!is_cat, 2],
                    name = "Other categories", legendgroup = "other", showlegend = first,
                    marker = list(color = "#D5DBDF", size = 4),
                    text = shoe_hover[!is_cat], hoverinfo = "text") %>%
        add_markers(x = xy[is_cat, 1], y = xy[is_cat, 2], name = cat_name,
                    marker = list(color = category_colors[[cat_name]], size = 5, opacity = 0.8),
                    text = shoe_hover[is_cat], hoverinfo = "text") %>%
        add_markers(x = xy[top5, 1], y = xy[top5, 2],
                    name = "Top 5 matches", legendgroup = "top5", showlegend = first,
                    marker = list(color = "#E74C3C", size = 11, symbol = "circle-open", line = list(width = 2)),
                    text = paste0("Match #", seq_len(NEIGHBORS), "<br>", shoe_hover[top5]), hoverinfo = "text") %>%
        add_markers(x = xy[query_row, 1], y = xy[query_row, 2],
                    name = "Selected photo", legendgroup = "selected", showlegend = first,
                    marker = list(color = "black", size = 12, symbol = "diamond",
                                  line = list(color = "#FFD43B", width = 2)),
                    text = paste("Selected ID:", query_data()$id), hoverinfo = "text") %>%
        layout(
          xaxis = list(title = sprintf("PC1: brightness (%.1f%%)", pca_data$var_explained[1])),
          yaxis = list(title = sprintf("PC2: shaft height (%.1f%%)", pca_data$var_explained[2])),
          annotations = list(text = title, x = 0.5, y = 1, xref = "paper", yref = "paper",
                             xanchor = "center", yanchor = "bottom", showarrow = FALSE)
        )
    })
    
    subplot(panels, nrows = ceiling(length(panels) / 2), shareX = TRUE, shareY = TRUE,
            titleX = TRUE, titleY = TRUE, margin = c(0.05, 0.05, 0.09, 0.09)) %>%
      layout(legend = list(orientation = "h", y = -0.1)) %>%
      config(displaylogo = FALSE)
  })
  
  # Category average minus overall average, all on one color scale
  output$xp_cat_diff <- renderPlot({
    bound <- max(vapply(cat_diff, function(d) max(abs(d)), numeric(1)))
    old <- par(mfrow = c(1, length(cat_diff)), mar = c(1, 1, 3, 1))
    on.exit(par(old))
    for (cat_name in category_levels) {
      plot_shoe(cat_diff[[cat_name]], paste(cat_name, "- average"), signed = TRUE,
                bound = bound, title_col = category_colors[[cat_name]],
                bottom = sprintf("difference size %.1f", sqrt(mean(cat_diff[[cat_name]]^2))))
    }
  })
  
  output$xp_alike_text <- renderText(sprintf(
    "%s and %s differ from the average in the most similar way (correlation r = %.2f; 1 = identical pattern), so their average shapes are hard to tell apart.",
    MOST_ALIKE$pair[1], MOST_ALIKE$pair[2], MOST_ALIKE$r))
  
  # Leave-one-out predictions of every catalogue shoe at the current K
  confusion <- reactive({
    D <- as.matrix(dist(pca_data$scores[, seq_len(input$K), drop = FALSE]))
    diag(D) <- Inf                                         # a shoe cannot be its own neighbour
    truth <- shoes_meta$category
    pred <- vapply(seq_len(nrow(D)), function(i) {
      predict_category(truth[order(D[i, ])[seq_len(NEIGHBORS)]])
    }, character(1))
    table(Actual = factor(truth, category_levels), Predicted = factor(pred, category_levels))
  })
  
  output$xp_confusion <- renderPlotly({
    cm <- unclass(confusion())
    pct <- 100 * cm / rowSums(cm)                          # share of each real category
    labels <- matrix(sprintf("%d<br>(%.0f%%)", cm, pct), nrow(cm))
    plot_ly(x = colnames(cm), y = rownames(cm), z = pct, type = "heatmap",
            colorscale = list(c(0, "#FFFFFF"), c(1, "#2A9D8F")), zmin = 0, zmax = 100,
            colorbar = list(title = "% of row"),
            text = matrix(sprintf("Real: %s<br>Predicted: %s<br>%d shoes (%.0f%%)",
                                  rownames(cm)[row(cm)], colnames(cm)[col(cm)], cm, pct), nrow(cm)),
            hoverinfo = "text") %>%
      add_annotations(x = colnames(cm)[col(cm)], y = rownames(cm)[row(cm)], text = labels,
                      showarrow = FALSE, font = list(color = ifelse(pct > 55, "white", "#264653"))) %>%
      layout(xaxis = list(title = "Predicted category", side = "top"),
             yaxis = list(title = "Real category", autorange = "reversed")) %>%
      config(displaylogo = FALSE)
  })
  
  output$xp_confusion_text <- renderUI({
    cm <- unclass(confusion())
    items <- lapply(category_levels, function(cat_name) {
      row <- cm[cat_name, ]
      wrong <- row[names(row) != cat_name]
      txt <- sprintf("%.0f%% correct", 100 * row[cat_name] / sum(row))
      if (sum(wrong) > 0) {
        top <- names(which.max(wrong))
        txt <- paste0(txt, sprintf("; most mistakes are predicted as %s (%d of %d mistakes).",
                                   top, max(wrong), sum(wrong)))
      }
      tags$li(HTML(paste0(cat_badge(cat_name), " ", txt)))
    })
    off <- cm; diag(off) <- 0
    big <- which(off == max(off), arr.ind = TRUE)[1, ]
    from <- rownames(cm)[big[1]]; to <- colnames(cm)[big[2]]
    asym <- tags$li(HTML(sprintf(
      "<b>Mistakes are one-sided:</b> %d %s are predicted as %s, but only %d %s are predicted as %s.%s",
      cm[from, to], tolower(from), tolower(to), cm[to, from], tolower(to), tolower(from),
      if (from == "Sandals" && to == "Slippers")
        " A sandal can look like a slipper with holes, but a slipper rarely looks like a sandal." else "")))
    tags$ul(items, asym)
  })

  # Tab 3: detail lost when a shoe is rebuilt from K PCs
  output$xp_lost_plot <- renderPlotly({
    k <- input$K
    lost <- 100 * LOST_BY_CAT[k, ]
    ord <- names(sort(lost))
    plot_ly(x = factor(ord, levels = ord), y = lost[ord], type = "bar",
            marker = list(color = unname(unlist(category_colors[ord]))),
            text = sprintf("%.0f%%", lost[ord]), textposition = "outside", cliponaxis = FALSE,
            hovertemplate = "%{x}: %{y:.1f}% of detail lost<extra></extra>") %>%
      layout(title = list(text = sprintf("Average detail lost at K = %d", k), font = list(size = 14)),
             xaxis = list(title = ""), yaxis = list(title = "Detail lost (%)", range = c(0, 100)),
             margin = list(t = 50)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })

  output$xp_lost_example <- renderPlot({
    k <- input$K
    old <- par(mfrow = c(1, 4)); on.exit(par(old))
    for (cat_name in names(LOST_EXAMPLES)) {
      id <- LOST_EXAMPLES[[cat_name]]
      v <- pca_data$X[id, ]
      plot_shoe(v, sprintf("%s %d\noriginal", cat_name, id))
      plot_shoe(reconstruct_shoe(v, k), sprintf("rebuilt from K = %d", k),
                bottom = sprintf("%.0f%% detail lost", 100 * LOST_SHARE[id, k]))
    }
  })

  output$xp_lost_text <- renderUI({
    k <- input$K
    lost <- sort(100 * LOST_BY_CAT[k, ])
    tags$li(HTML(sprintf("At K = %d: %s. %s lose the most and %s the least.", k,
                         paste(sprintf("%s %.0f%%", vapply(names(lost), cat_badge, character(1)), lost), collapse = ", "),
                         names(lost)[length(lost)], tolower(names(lost)[1]))))
  })
  
  # Tab 3 ----------------------------------------------------------
  output$xp_answer3 <- renderText({
    hard_curve <- loo_result$by_cat[, hardest]
    sprintf("No. Overall accuracy levels off at about %.0f%% (best K = %d), and %s even get worse with more PCs: %.0f%% at K = %d, %.0f%% at K = %d.",
            100 * loo_result$overall[LOO_BEST_K], LOO_BEST_K, tolower(hardest),
            100 * max(hard_curve), which.max(hard_curve), 100 * hard_curve[K_MAX], K_MAX)
  })
  
  output$xp_accuracy <- renderPlotly({
    res <- loo_result
    p <- plot_ly() %>%
      add_lines(x = res$K, y = 100 * res$overall, name = "Overall",
                line = list(color = "black", width = 4),
                hovertext = sprintf("Overall<br>K = %d: %.1f%%", res$K, 100 * res$overall), hoverinfo = "text")
    for (cat_name in category_levels) {
      acc <- 100 * res$by_cat[, cat_name]
      p <- p %>%
        add_lines(x = res$K, y = acc, name = cat_name,
                  line = list(color = category_colors[[cat_name]], width = 2, dash = "dash"),
                  hovertext = sprintf("%s<br>K = %d: %.1f%%", cat_name, res$K, acc), hoverinfo = "text")
    }
    p %>%
      layout(xaxis = list(title = "Number of PCs (K)"),
             yaxis = list(title = "Leave-one-out accuracy (%)", range = c(0, 100)),
             legend = list(orientation = "h", y = -0.2),
             shapes = list(
               list(type = "line", x0 = input$K, x1 = input$K, y0 = 0, y1 = 100,
                    line = list(color = "#E76F51", dash = "dot")),
               list(type = "line", x0 = LOO_BEST_K, x1 = LOO_BEST_K, y0 = 0, y1 = 100,
                    line = list(color = "grey40", dash = "dash"))),
             annotations = list(
               list(x = input$K, y = 100, text = sprintf("Selected K = %d", input$K),
                    showarrow = FALSE, xanchor = "left", yanchor = "top", font = list(color = "#E76F51")),
               list(x = LOO_BEST_K, y = 6, text = sprintf("Best K = %d", LOO_BEST_K),
                    showarrow = FALSE, xanchor = "left"))) %>%
      config(displaylogo = FALSE)
  })
  
  output$xp_accuracy_text <- renderUI({
    res <- loo_result
    items <- lapply(category_levels, function(cat_name) {
      acc <- res$by_cat[, cat_name]
      tags$li(HTML(paste0(cat_badge(cat_name), sprintf(
        " best %.0f%% at K = %d; %.0f%% at the best overall K = %d; %.0f%% at K = %d.",
        100 * max(acc), which.max(acc), 100 * acc[LOO_BEST_K], LOO_BEST_K, 100 * acc[K_MAX], K_MAX))))
    })
    tagList(
      p(sprintf("Overall accuracy rises quickly up to about K = 10–20, then stays flat around %.0f%%. The best overall K (%d) is a compromise between categories:",
                100 * res$overall[LOO_BEST_K], LOO_BEST_K)),
      tags$ul(items)
    )
  })
  
  output$pca_step6 <- renderPlot({
    cum <- cumsum(pca_data$var_explained)
    ks <- sort(unique(c(1L, 5L, LOO_BEST_K, min(50L, K_MAX), input$K)))
    ks <- ks[ks <= K_MAX]
    old <- par(mfrow = c(1, length(ks) + 1), mar = c(1, 1, 3, 1))   # +1 for the original photo
    on.exit(par(old))
    
    plot_shoe(query_data()$vector, paste0("Original\n(ID ", query_data()$id, ")"),
              bottom = "all 4,096 pixels")
    for (k in ks) {
      lab <- c(if (k == LOO_BEST_K) "best K", if (k == input$K) "selected")
      plot_shoe(
        reconstruct_shoe(query_data()$vector, k),
        paste0("K = ", k, if (length(lab)) paste0("\n(", paste(lab, collapse = ", "), ")") else ""),
        bottom = sprintf("%.0f%% variation", cum[k])
      )
    }
  })
  

  # Tab 2 addition: which PCs separate each category (|t| bars, top 2 in green)
  make_t_plot <- function() {
    pc_names <- paste0("PC", seq_len(DISC_PCS))
    y_max <- 1.15 * max(pc_t_stats)                 # same scale in every panel
    panels <- lapply(category_levels, function(cat_name) {
      t_vals <- as.numeric(pc_t_stats[, cat_name])
      is_top2 <- seq_len(DISC_PCS) %in% best_t_pcs[, cat_name]
      plot_ly(x = pc_names, y = t_vals, type = "bar", showlegend = FALSE,
              marker = list(color = ifelse(is_top2, "#18BC9C", "#BDC3C7")),
              text = ifelse(is_top2, sprintf("%.1f", t_vals), ""), textposition = "outside",
              textfont = list(size = 11, color = "#2C3E50"), cliponaxis = FALSE,
              hovertext = sprintf("%s vs. all other shoes<br>%s: |t| = %.1f", cat_name, pc_names, t_vals),
              hoverinfo = "text") %>%
        layout(xaxis = list(categoryorder = "array", categoryarray = pc_names),
               yaxis = list(range = c(0, y_max)),
               annotations = list(text = paste0("<b>", cat_name, "</b>"), x = 0.5, y = 1,
                                  xref = "paper", yref = "paper", xanchor = "center", yanchor = "bottom",
                                  showarrow = FALSE, font = list(color = category_colors[[cat_name]])))
    })
    subplot(panels, nrows = ceiling(length(panels) / 2), shareX = TRUE,
            margin = c(0.04, 0.04, 0.09, 0.05)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  }
  output$xp_t_plot <- renderPlotly(make_t_plot())

  # Tab 4: worked example of standardizing (same two differences, before and after)
  std_example <- local({
    sds <- apply(pca_data$scores[, c(1, 6)], 2, sd)
    diff <- c(1000, 500)
    raw <- diff^2; z <- (diff / sds)^2
    list(sds = sds, diff = diff, raw = raw, z = z)
  })
  output$xp_std_table <- renderTable({
    e <- std_example
    data.frame(
      ` ` = c("PC1", "PC6"),
      `Score difference` = format(e$diff, big.mark = ","),
      `Current: difference squared` = sprintf("%s (%.0f%% of the distance)", format(e$raw, big.mark = ","), 100 * e$raw / sum(e$raw)),
      `Usual spread (SD)` = format(round(e$sds), big.mark = ","),
      `In SDs` = sprintf("%.2f", e$diff / e$sds),
      `Standardized: (in SDs) squared` = sprintf("%.2f (%.0f%% of the distance)", e$z, 100 * e$z / sum(e$z)),
      check.names = FALSE)
  }, striped = TRUE, bordered = TRUE, align = "l")
  output$xp_std_text <- renderUI({
    e <- std_example
    tags$ul(
      tags$li(sprintf("Current: PC1 scores are spread much wider (SD %s) than PC6 scores (SD %s), so the PC1 difference takes %.0f%% of the distance and PC6 is almost ignored.",
                      format(round(e$sds[1]), big.mark = ","), format(round(e$sds[2]), big.mark = ","), 100 * e$raw[1] / sum(e$raw))),
      tags$li(sprintf("But 1,000 on PC1 is only %.1f usual steps, while 500 on PC6 is %.1f usual steps: the shoes really differ more on PC6.",
                      e$diff[1] / e$sds[1], e$diff[2] / e$sds[2])),
      tags$li(sprintf("Standardized: each difference is first divided by that PC's SD (like standard scores in exams), so PC6 now takes %.0f%% of the distance.",
                      100 * e$z[2] / sum(e$z))),
      tags$li("This matters because tab 2 shows that sandals, shoes and slippers are separated by small PCs (PC3, PC4, PC6), which the current distance hardly hears.")
    )
  })

  output$xp_weight_table <- renderTable({
    data.frame(
      Check = paste("Assume", category_levels),
      `PCs weighted x3` = vapply(category_levels, function(cat_name) sprintf("PC%d, PC%d", best_t_pcs[1, cat_name], best_t_pcs[2, cat_name]), character(1)),
      `Their |t|` = vapply(category_levels, function(cat_name) sprintf("%.1f, %.1f", pc_t_stats[best_t_pcs[1, cat_name], cat_name], pc_t_stats[best_t_pcs[2, cat_name], cat_name]), character(1)),
      check.names = FALSE)
  }, striped = TRUE, bordered = TRUE, align = "l")

  output$xp_t_text <- renderUI({
    best <- apply(pc_t_stats, 2, max)
    top_pc <- best_t_pcs[1, ]
    strong_cat <- names(which.max(best))
    others <- setdiff(category_levels, strong_cat)
    acc <- methods_result$acc
    gain <- acc["Standardized + 5-check", "Overall"] - acc["Standardized PCs", "Overall"]
    tagList(
      tags$li(HTML(sprintf("%s are set apart by one PC: PC%d reaches |t| = %.1f.",
                           cat_badge(strong_cat), top_pc[strong_cat], best[strong_cat]))),
      tags$li(HTML(paste0("For the others even the best PC is much smaller: ",
                          paste(sprintf("%s PC%d %.1f", vapply(others, cat_badge, character(1)), top_pc[others], best[others]),
                                collapse = ", "),
                          sprintf(" (%.0f%% to %.0f%% of the %s' PC%d). Every other PC is lower still.",
                                  100 * min(best[others]) / best[strong_cat], 100 * max(best[others]) / best[strong_cat],
                                  tolower(strong_cat), top_pc[strong_cat])))),
      tags$li(strong("So no single PC, or pair of PCs, separates sandals, shoes and slippers. "),
              sprintf("Using only each category's top 2 PCs reaches just %.0f%%, and giving them 3 times the weight adds %.1f points (tab 4).",
                      100 * acc["One-vs-rest (2 PCs per category)", "Overall"], 100 * gain))
    )
  })

  output$xp_diff_size_text <- renderText({
    size <- vapply(cat_diff, function(d) sqrt(mean(d^2)), numeric(1))
    sprintf("Difference size (under each image, average pixel difference): %s. %s are the closest to the average shoe, so they have no strong pattern of their own.",
            paste(sprintf("%s %.1f", names(size), size), collapse = ", "), names(which.min(size)))
  })

  # Tab 4: can we do better?
  method_acc <- methods_result$acc
  current_name <- rownames(method_acc)[1]

  output$xp_answer4 <- renderText({
    best_name <- rownames(method_acc)[which.max(method_acc[, "Overall"])]
    std_gain <- 100 * (method_acc["Standardized PCs", "Overall"] - method_acc[current_name, "Overall"])
    sprintf("A little. Giving every PC the same weight raises accuracy by %.1f points, and the best idea (%s) reaches %.1f%%, up from %.1f%%. But no idea goes above %.0f%%: the limit is in the images, not in the method.",
            std_gain, best_name, 100 * max(method_acc[, "Overall"]), 100 * method_acc[current_name, "Overall"],
            ceiling(100 * max(method_acc[, "Overall"])))
  })

  output$xp_methods_plot <- renderPlotly({
    col <- input$xp_method_view
    if (is.null(col)) col <- "Overall"
    vals <- 100 * method_acc[, col]
    now <- vals[[current_name]]
    names_ord <- rev(rownames(method_acc))            # current method at the top
    colors <- ifelse(names_ord == current_name, "#264653",
                     ifelse(vals[names_ord] > now + 0.5, "#2A9D8F",
                            ifelse(vals[names_ord] < now - 0.5, "#E76F51", "#A8B5BF")))
    plot_ly(x = vals[names_ord], y = names_ord, type = "bar", orientation = "h",
            marker = list(color = colors),
            text = sprintf("%.1f%%", vals[names_ord]), textposition = "outside",
            hovertext = sprintf("%s<br>%s<br>%s accuracy: %.1f%% (%+.1f vs. now)",
                                names_ord, METHOD_GROUPS[names_ord], col, vals[names_ord], vals[names_ord] - now),
            hoverinfo = "text") %>%
      layout(xaxis = list(title = paste(col, "accuracy (%)"), range = c(0, 105)),
             yaxis = list(title = "", categoryorder = "array", categoryarray = names_ord),
             margin = list(l = 10),
             shapes = list(list(type = "line", x0 = now, x1 = now, y0 = 0, y1 = 1, yref = "paper",
                                line = list(color = "#264653", dash = "dash")))) %>%
      config(displaylogo = FALSE)
  })

  output$xp_methods_text <- renderUI({
    col <- input$xp_method_view
    if (is.null(col)) col <- "Overall"
    vals <- 100 * method_acc[, col]
    best <- names(which.max(vals))
    tags$li(sprintf("%s: the current method gets %.1f%%; the best idea is %s with %.1f%%.",
                    col, vals[[current_name]], best, max(vals)))
  })

  output$xp_methods_table <- renderTable({
    df <- data.frame(Idea = unname(METHOD_GROUPS[rownames(method_acc)]), Method = rownames(method_acc),
                     check.names = FALSE)
    cbind(df, as.data.frame(lapply(as.data.frame(method_acc), function(v) sprintf("%.1f%%", 100 * v)),
                            check.names = FALSE))
  }, striped = TRUE, bordered = TRUE, spacing = "s")

  # DATA 1 TAB
  a_long <- reactive({
    validate(need(length(input$a_rules) > 0L, "Select at least one counting rule."))
    req(input$year_range)
    df <- lyrics_data[lyrics_data$year >= input$year_range[1] &
                        lyrics_data$year <= input$year_range[2], , drop = FALSE]
    long <- lyrics_make_long(df, input$a_rules, isTRUE(input$a_hive))
    validate(need(nrow(long) > 0L, "No valid songs match the selection."))
    long
  })
  
  a_yearly <- reactive({
    a_long() %>%
      dplyr::group_by(year, series) %>%
      dplyr::summarise(mean_pct = mean(pct), .groups = "drop")
  })
  
  output$a_stats <- renderTable({
    a_long() %>%
      dplyr::group_by(Series = series) %>%
      dplyr::summarise(
        Songs = dplyr::n(),
        `Mean (%)` = round(mean(pct), 1),
        `Median (%)` = round(median(pct), 1),
        .groups = "drop"
      )
  }, striped = TRUE, bordered = TRUE)
  
  output$year_plot <- renderPlot({
    data <- a_yearly()
    ggplot2::ggplot(data, ggplot2::aes(x = year, y = mean_pct, colour = series, group = series)) +
      ggplot2::geom_line(linewidth = 1.05) +
      ggplot2::geom_point(size = 2.4) +
      ggplot2::scale_x_continuous(breaks = sort(unique(data$year))) +
      ggplot2::scale_y_continuous(limits = c(0, 100)) +
      ggplot2::labs(title = "English Usage in K-pop Lyrics",
                    x = "Year", y = "Average English share (%)", colour = NULL) +
      lyrics_plot_theme() +
      ggplot2::theme(legend.position = if (nlevels(data$series) > 1L) "bottom" else "none")
  })
  
  output$year_plot_tooltip <- renderUI({
    event <- input$year_plot_hover
    if (is.null(event)) event <- input$year_plot_click
    if (is.null(event) || is.null(event$coords_css)) return(NULL)
    
    yearly <- a_yearly()
    point <- nearPoints(yearly, event, xvar = "year", yvar = "mean_pct",
                        threshold = 15, maxpoints = 1)
    if (nrow(point) == 0L) return(NULL)
    
    div(
      class = "d1-plot-tooltip",
      style = sprintf("left: %.0fpx; top: %.0fpx;",
                      event$coords_css$x, event$coords_css$y),
      strong(point$year),
      if (nlevels(yearly$series) > 1L) span(" · ", as.character(point$series)),
      br(),
      sprintf("Average English share: %.1f%%", point$mean_pct)
    )
  })
  
  hive_filtered <- reactive({
    req(input$year_range, input$hive_group)
    df <- lyrics_data[lyrics_data$year >= input$year_range[1] &
                        lyrics_data$year <= input$year_range[2] &
                        !is.na(lyrics_data$is_hive), , drop = FALSE]
    if (input$hive_group != "all") df <- df[df$is_hive == input$hive_group, , drop = FALSE]
    validate(need(nrow(df) > 0L, "No songs match this group and year range."))
    df$group <- ifelse(df$is_hive == "true", "HYBE", "Non-HYBE")
    df
  })
  
  output$hive_stats <- renderTable({
    hive_filtered() %>%
      dplyr::group_by(Group = group) %>%
      dplyr::summarise(
        Songs = dplyr::n(),
        `Mean (%)` = round(mean(pct_main), 1),
        `Median (%)` = round(median(pct_main), 1),
        .groups = "drop"
      )
  }, striped = TRUE, bordered = TRUE)
  
  output$hive_plot <- renderPlot({
    data <- hive_filtered() %>%
      dplyr::group_by(group) %>%
      dplyr::summarise(mean_pct = mean(pct_main), .groups = "drop")
    ggplot2::ggplot(data, ggplot2::aes(x = group, y = mean_pct, fill = group)) +
      ggplot2::geom_col(width = 0.55) +
      ggplot2::geom_text(ggplot2::aes(label = sprintf("%.1f%%", mean_pct)), vjust = -0.5, size = 4) +
      ggplot2::scale_y_continuous(limits = c(0, 105)) +
      ggplot2::scale_fill_manual(values = c("HYBE" = "#18BC9C", "Non-HYBE" = "#3498DB")) +
      ggplot2::labs(title = "English Share by Company Affiliation",
                    x = NULL, y = "Mean English share (%)") +
      lyrics_plot_theme() +
      ggplot2::theme(legend.position = "none")
  })
  
  c_long <- reactive({
    lyrics_make_long(lyrics_data, "main", isTRUE(input$c_hive))
  })
  
  output$c_stats <- renderTable({
    req(input$c_thr)
    c_long() %>%
      dplyr::group_by(Series = series) %>%
      dplyr::summarise(
        Songs = dplyr::n(),
        `Mean (%)` = round(mean(pct), 1),
        `Median (%)` = round(median(pct), 1),
        `Above Threshold (%)` = round(mean(pct >= input$c_thr) * 100, 1),
        .groups = "drop"
      )
  }, striped = TRUE, bordered = TRUE)
  
  output$c_plot <- renderPlot({
    req(input$c_thr)
    data <- c_long() %>%
      dplyr::group_by(year, series) %>%
      dplyr::summarise(share = mean(pct >= input$c_thr) * 100, .groups = "drop")
    data$year_label <- factor(data$year, levels = sort(unique(data$year)))
    ggplot2::ggplot(data, ggplot2::aes(x = year_label, y = share, fill = series)) +
      ggplot2::geom_col(position = ggplot2::position_dodge(width = 0.8), width = 0.7) +
      ggplot2::geom_text(ggplot2::aes(label = sprintf("%.1f%%", share)),
                         position = ggplot2::position_dodge(width = 0.8), vjust = -0.4, size = 3) +
      ggplot2::scale_y_continuous(limits = c(0, 105)) +
      ggplot2::labs(title = sprintf("Songs with at Least %d%% English", input$c_thr),
                    x = "Year", y = "Share of songs (%)", fill = NULL) +
      lyrics_plot_theme() +
      ggplot2::theme(legend.position = if (nlevels(data$series) > 1L) "bottom" else "none")
  })
  
  # DATA 2 TAB
  s <- d2_entry_summary
  mono <- s[s$competition == D2_COMP_GROUPS[1], ]
  many <- s[s$competition == D2_COMP_GROUPS[3], ]
  below_default <- d2_new_routes$lasted_12[d2_new_routes$first3 < 1600]
  above_default <- d2_new_routes$lasted_12[d2_new_routes$first3 >= 1600]
  early_exit <- mean(d2_exits$months <= 8)

  output$d2_findings <- renderUI({
    tags$ol(
      class = "xp-findings",
      tags$li(sprintf("When a second airline joins a one-airline route, the route grows %.0f%% more than its region; on routes with 4+ airlines, only %.0f%% more.",
                      100 * (mono$route_total - 1), 100 * (many$route_total - 1))),
      tags$li(sprintf("%.0f%% of new routes last at least 12 months, and %.0f%% of the routes that fail stop within 8 months.",
                      100 * mean(d2_new_routes$lasted_12), 100 * early_exit)),
      tags$li(sprintf("Routes with fewer than about 1,600 passengers a month in their first 3 months last a year only %.0f%% of the time (%.0f%% for the others).",
                      100 * mean(below_default), 100 * mean(above_default)))
    )
  })

  # Tab 1 ----------------------------------------------------------
  output$d2_answer1 <- renderText(sprintf(
    "It depends on the competition. A second airline on a one-airline route grows the route by %s; on routes with 4+ airlines the total barely moves (%s).",
    pct_change(mono$route_total), pct_change(many$route_total)))

  output$d2_event_plot <- renderPlotly({
    groups <- input$d2_event_groups
    validate(need(length(groups) > 0, "Select at least one group."))
    p <- plot_ly()
    for (g in groups) {
      dg <- d2_event[d2_event$competition == g, ]
      p <- p %>% add_trace(x = dg$k, y = dg$ratio, type = "scatter", mode = "lines+markers", name = g,
                           line = list(color = D2_COMP_COLORS[[g]], width = 3),
                           marker = list(color = D2_COMP_COLORS[[g]], size = 7),
                           hovertext = sprintf("%s<br>Month %+d: %.2f (%s vs region)<br>%d routes",
                                               g, dg$k, dg$ratio, pct_change(dg$ratio), dg$n),
                           hoverinfo = "text")
    }
    p %>%
      layout(xaxis = list(title = "Months since the new airline's first month", dtick = 1, zeroline = FALSE),
             yaxis = list(title = "Route passengers vs a year before, ÷ region"),
             legend = list(orientation = "h", y = -0.2),
             shapes = list(
               list(type = "line", x0 = -0.5, x1 = -0.5, y0 = 0, y1 = 1, yref = "paper",
                    line = list(color = "grey30", dash = "dash")),
               list(type = "line", x0 = 0, x1 = 1, xref = "paper", y0 = 1, y1 = 1,
                    line = list(color = "grey60", dash = "dot"))),
             annotations = list(list(x = -0.5, y = 1, yref = "paper", text = "New airline arrives",
                                     showarrow = FALSE, xanchor = "left", yanchor = "top"))) %>%
      config(displaylogo = FALSE)
  })

  output$d2_event_text <- renderUI({
    peak <- d2_event %>% filter(k >= 0) %>% group_by(competition) %>% slice_max(ratio, n = 1)
    HTML(paste0(strong("After the entry: "), paste(sprintf("%s peaks at %.2f (month %d)", peak$competition, peak$ratio, peak$k),
                                                    collapse = "; "),
                ". The one-airline routes jump within 2 months; the 4+ routes hardly move."))
  })

  output$d2_effect_plot <- renderPlotly({
    lab <- sprintf("%s<br>(%d entries)", s$competition, s$n)
    plot_ly(x = lab, y = 100 * (s$route_total - 1), type = "bar", name = "Whole route (all airlines)",
            marker = list(color = "#2A9D8F"), text = pct_change(s$route_total), textposition = "outside",
            hovertext = sprintf("%s<br>Whole route: %s", s$competition, pct_change(s$route_total)),
            hoverinfo = "text", cliponaxis = FALSE) %>%
      add_trace(y = 100 * (s$incumbents - 1), name = "Airlines already there", marker = list(color = "#A8B5BF"),
                text = pct_change(s$incumbents),
                hovertext = sprintf("%s<br>Airlines already there: %s", s$competition, pct_change(s$incumbents))) %>%
      layout(barmode = "group",
             xaxis = list(title = "", categoryorder = "array", categoryarray = lab),
             yaxis = list(title = "Change vs a year before, relative to region (%)", zeroline = TRUE),
             legend = list(orientation = "h", y = -0.2), margin = list(t = 30)) %>%
      config(displaylogo = FALSE)
  })

  output$d2_effect_text <- renderUI({
    tagList(
      tags$li(HTML(sprintf("<b>One airline:</b> the route grows %s while the airline already there loses only %s, so most of the new airline's passengers are new travellers.",
                           pct_change(mono$route_total), sub("^-", "", pct_change(mono$incumbents))))),
      tags$li(HTML(sprintf("<b>4+ airlines:</b> the route grows %s and the new airline gets a median share of only %.0f%%: it takes passengers from the others.",
                           pct_change(many$route_total), 100 * many$new_share))),
      tags$li(HTML(sprintf("<b>Was the route already growing?</b> In the 6 months <i>before</i> the entry the routes grew %s (one airline), %s (2–3) and %s (4+) vs their region, much less than the jump after.",
                           pct_change(s$before_entry[1]), pct_change(s$before_entry[2]), pct_change(s$before_entry[3]))))
    )
  })

  # Tab 2 ----------------------------------------------------------
  output$d2_answer2 <- renderText(sprintf(
    "Early. %.0f%% of new routes last a year. Of those that do not, %.0f%% stop within 8 months, and a weak first 3 months is the clearest warning.",
    100 * mean(d2_new_routes$lasted_12), 100 * early_exit))

  surv_split <- reactive({
    th <- input$d2_threshold
    list(th = th,
         above = d2_new_routes[d2_new_routes$first3 >= th, ],
         below = d2_new_routes[d2_new_routes$first3 < th, ])
  })

  output$d2_surv_plot <- renderPlotly({
    sp <- surv_split()
    add_curve <- function(p, df, name, color, dash = "solid") {
      if (nrow(df) == 0) return(p)
      y <- 100 * surv_curve(df)
      p %>% add_trace(x = D2_SURV_MONTHS, y = y, type = "scatter", mode = "lines",
                      name = sprintf("%s (%d routes)", name, nrow(df)),
                      line = list(color = color, width = 3, dash = dash, shape = "hv"),
                      hovertext = sprintf("%s<br>Month %d: %.0f%% still flying", name, D2_SURV_MONTHS, y),
                      hoverinfo = "text")
    }
    plot_ly() %>%
      add_curve(d2_new_routes, "All new routes", "#A8B5BF", "dot") %>%
      add_curve(sp$above, sprintf("%s+ passengers/month", format(sp$th, big.mark = ",")), "#2A9D8F") %>%
      add_curve(sp$below, sprintf("Under %s", format(sp$th, big.mark = ",")), "#E76F51") %>%
      layout(xaxis = list(title = "Months since the route started", dtick = 2),
             yaxis = list(title = "Still flying (%)", range = c(0, 105)),
             legend = list(orientation = "h", y = -0.2),
             shapes = list(list(type = "line", x0 = 12, x1 = 12, y0 = 0, y1 = 1, yref = "paper",
                                line = list(color = "grey40", dash = "dash"))),
             annotations = list(list(x = 12, y = 1, yref = "paper", text = "1 year", showarrow = FALSE,
                                     xanchor = "left", yanchor = "top"))) %>%
      config(displaylogo = FALSE)
  })

  output$d2_surv_text <- renderUI({
    sp <- surv_split()
    tags$li(HTML(sprintf(
      "At the selected split (%s passengers a month): <b>%.0f%%</b> of the routes above it still fly after 12 months, but only <b>%.0f%%</b> of the %d routes below it.",
      format(sp$th, big.mark = ","), 100 * mean(sp$above$lasted_12), 100 * mean(sp$below$lasted_12), nrow(sp$below))))
  })

  output$d2_exit_plot <- renderPlotly({
    counts <- table(factor(d2_exits$months, levels = 1:11))
    m <- as.integer(names(counts))
    plot_ly(x = m, y = as.integer(counts), type = "bar",
            marker = list(color = ifelse(m <= 8, "#E76F51", "#C9D3DA")),
            text = as.integer(counts), textposition = "outside", cliponaxis = FALSE,
            hovertext = sprintf("Stopped after %d month(s): %d routes", m, as.integer(counts)), hoverinfo = "text") %>%
      layout(xaxis = list(title = "Months of flying before the route stopped", dtick = 1),
             yaxis = list(title = "Routes"), margin = list(t = 30)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })

  output$d2_exit_text <- renderText(sprintf(
    "%d of the %d routes stopped within a year. %.0f%% of them (coral) stopped within 8 months and half within %d months.",
    nrow(d2_exits), nrow(d2_new_routes), 100 * early_exit, as.integer(median(d2_exits$months))))

  # Tab 3 ----------------------------------------------------------
  output$d2_route_plot <- renderPlotly({
    req(input$d2_airport)
    df <- routes[routes$airport == input$d2_airport, ]
    validate(need(nrow(df) > 0, "No scheduled passenger flights to this airport."))
    order_airlines <- df %>% group_by(airline) %>% summarise(first = min(t)) %>% arrange(desc(first))
    months <- seq(min(df$t), T_LAST)
    z <- matrix(NA_real_, nrow(order_airlines), length(months))
    z[cbind(match(df$airline, order_airlines$airline), match(df$t, months))] <- df$passengers
    entries_here <- d2_entries[d2_entries$airport == input$d2_airport, ]
    plot_ly(x = t_label(months), y = order_airlines$airline, z = z, type = "heatmap",
            colorscale = list(c(0, "#E8F5F3"), c(1, "#264653")), colorbar = list(title = "Passengers"),
            hovertemplate = "%{y}<br>%{x}: %{z:,} passengers<extra></extra>") %>%
      layout(xaxis = list(title = "", type = "category", categoryorder = "array",
                          categoryarray = t_label(months), nticks = 12),
             yaxis = list(title = ""),
             shapes = lapply(entries_here$start, function(t0) list(
               type = "line", x0 = t_label(t0), x1 = t_label(t0), y0 = 0, y1 = 1, yref = "paper",
               line = list(color = "#E76F51", dash = "dash")))) %>%
      config(displaylogo = FALSE)
  })

  output$d2_route_table <- renderTable({
    e <- d2_entries[d2_entries$airport == input$d2_airport, ]
    validate(need(nrow(e) > 0, "No new airline arrived here between January 2024 and January 2026 (dashed lines appear when one did)."))
    data.frame(
      `New airline` = e$airline,
      `First month` = t_label(e$start),
      `Airlines already there` = e$incumbents,
      `Whole route` = pct_change(e$route_total),
      `Airlines already there: change` = pct_change(e$incumbents_change),
      `New airline's share` = sprintf("%.0f%%", 100 * e$new_share),
      check.names = FALSE)
  }, striped = TRUE, bordered = TRUE, spacing = "s")
  
  # AI TAB
  output$ai_table <- renderTable({
    data.frame(
      Tab = c("PCA", "Data 1", "Data 2", "AI"),
      `R Shiny (AI vs Team)` = rep("TODO: summarize AI vs team work for R Shiny", 4),
      `Streamlit (AI vs Team)` = rep("TODO: summarize AI vs team work for Streamlit", 4),
      check.names = FALSE
    )
  }, striped = TRUE, bordered = TRUE)
  
  output$ai_reflection <- renderTable({
    data.frame(
      Member = c("박선우", "송현정", "한우영", "신유진", "Florian Urthaler"),
      Reflection = rep("TODO: 1-2 paragraphs (what AI helped with, where it failed, what you learned)", 5)
    )
  }, striped = TRUE, bordered = TRUE)
  
  output$ai_contribution <- renderTable({
    data.frame(
      Member = c("박선우", "송현정", "한우영", "신유진", "Florian Urthaler"),
      Contribution = rep("TODO: exact contribution of each member", 5)
    )
  }, striped = TRUE, bordered = TRUE)
}

shinyApp(ui = ui, server = server)