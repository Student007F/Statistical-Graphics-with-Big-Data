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


# 2. DATA 1: HOW POP-LIKE HAVE KOREAN SONGS BECOME? -----------
# The Data 1 analysis lives in pre_final_final/: R/ (analysis, helpers, scene analysis, screen text),
# cache/results.rds (all results, computed once) and scene_data/ (scene analysis CSV files).
# The Excel sources are in data/.
D1_DIR <- "pre_final_final"
for (f in c("analysis.R", "helpers.R", "scene.R", "scene_ui.R", "scene_v8_plots.R", "scene_v8_ui.R", "ui_parts.R")) {
  source(file.path(D1_DIR, "R", f), local = TRUE, encoding = "UTF-8")
}

res <- load_results(D1_DIR)          # R/analysis.R

# 화면에 보일 감정 이름 바꾸기 (계산은 원래 이름 그대로 하고, 결과의 이름표만 영어로 교체: R/helpers.R의 relabel)
res <- relabel(res)
E   <- res$EMO
V   <- res$conf$valid             # 영어 비율 등 변수 검증 결과
cv  <- res$conv                   # 수렴(거리) 결과
OV  <- res$overview
K   <- res$kpop; tr <- K$trend    # K-pop 경향
# ③-2 감정별 고정 색과 기본 선택
EPAL <- emo_en(c("로맨틱" = "#D4537E", "신남" = "#E24B4A", "자신감" = "#EF9F27", "희망" = "#1D9E75",
                 "비탄" = "#185FA5", "슬픔" = "#7F77DD", "생각에 잠김·그리움" = "#639922",
                 "평온" = "#85B7EB", "몽환" = "#AFA9EC", "진심" = "#BA7517", "행복" = "#F0997B",
                 "쾌활" = "#97C459", "흥분" = "#D85A30", "분노" = "#A32D2D", "공격적" = "#5F5E5A",
                 "불안" = "#0F6E56", "비관" = "#888780", "우울" = "#534AB7"))
EPAL <- EPAL[names(EPAL) %in% E]
if (length(miss <- setdiff(E, names(EPAL)))) EPAL[miss] <- "#9A9992"
DEF7 <- intersect(c("Romantic", "Gleeful", "Confident", "Hopeful", "Mournful", "Sad", "Brooding"), E)

def6 <- tr$emotion[order(-abs(tr$slope))][1:6]   # 20년간 가장 많이 변한 6개 감정
rest12 <- E[!E %in% def6]                          # 나머지 12개 감정
COL6 <- c("#e3120b", "#2e6f8e", "#e69f00", "#009e73", "#8e44ad", "#5b6670")

KKAKKUNG <- function() div(class = "kkakkung", "까꿍")   # 아직 비어 있는 탭 ("Peekaboo")

# 2번 탭: 장면 분석 소주제 표 (팀원 sumtab과 같은 칸)
SC_SUMTAB <- data.frame(
  Step = c(paste0("Step ④ · ", scn("이별"), " songs shrank"), "Step ⑤ · English grew within the same scene", "Step ⑥ · The opposite direction"),
  Question = c("Which scenes' songs shrank or grew, and why did that narrow the gap with pop songs",
               "What changed within songs of the same scene",
               "Was there anything that widened the gap with pop songs"),
  `What we learned` = c(paste0("Songs of the 3 ", scn("이별"), "-related scenes, whose emotions differ most from pop, fell from 47 to 19 out of 100 K-pop emotion words. The shrinking breakup scenes alone cut the gap with pop (2006–10 = 100) by 39 points, but growth of ", scn_en("자연·풍경"), " and others gave some back, so the scene mix change as a whole cut it by 21 points (of the 53 points narrowed)"),
                        paste0("More English within the same scene cut the gap with pop by 13 points. ", scn("당당함"), " songs came to sing ", emo("신남"), "·", emo("자신감"), " more in English (4.5% → 11.7%) than in Korean (12.0% → 6.8%)"),
                        paste0(emo("몽환"), " rose from 2.4% to 6.8%, passing pop songs (2.9%) and widening the gap by 6 points; half of that came from the ", scn("자연·풍경"), " scene")),
  `Analyses behind it` = c("Introduction · Step ④-1 scene weight · ④-2 gap with pop by scene · ④-3 contribution of scene mix", "Step ⑤-1 English share by scene · ⑤-2 contribution by scene · ⑤-3 the Self-Assertion (당당함) scene", "Step ⑥-1 Dreamy share · ⑥-2 Dreamy contribution by scene"),
  check.names = FALSE)


# 2B. INCHEON AIRPORT DATA (DATA 2) ---------------------------
# Made by prepare_data2_routes.R from airport_master_v2.csv: scheduled international passenger
# flights, one row = one airline x one destination airport x one month (both directions).
#   passengers = start or end the trip at Incheon, transfer = change planes at Incheon,
#   flights = number of flights (recorded from January 2025 only)
ROUTES_FILE <- file.path(DATA_DIR, "incheon_routes_monthly.csv")
routes <- read.csv(ROUTES_FILE, stringsAsFactors = FALSE, fileEncoding = "UTF-8")

D2_CARRIERS <- c("Korean LCC", "Korean full-service", "Foreign airlines")
D2_CARRIER_COLORS <- c("Korean LCC" = "#E76F51", "Korean full-service" = "#264653", "Foreign airlines" = "#A8B5BF")
routes$carrier <- ifelse(routes$airline_group %in% D2_CARRIERS[1:2], routes$airline_group, "Foreign airlines")
D2_REGIONS <- c("Americas", "Europe", "China", "Japan", "Southeast Asia", "Northeast Asia")
D2_CHUSEOK <- c("2018" = "Sep", "2019" = "Sep", "2023" = "Sep–Oct", "2024" = "Sep", "2025" = "Oct")
pct <- function(x, digits = 0) sprintf(paste0("%.", digits, "f%%"), 100 * x)

# Tab 1: demand by month in normal years (no COVID 2020-22, no recovery year 2023;
# Japan 2019 left out because of the boycott). Passengers per DAY, so February (28-29 days)
# is not low just because it is short. idx: 1.00 = that year's average month.
D2_NORMAL_YEARS <- c(2018, 2019, 2024, 2025)
days_in <- function(y, m) c(31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m] + (m == 2 & y %% 4 == 0)
d2_demand <- routes %>%
  filter(year %in% D2_NORMAL_YEARS, region %in% D2_REGIONS, !(region == "Japan" & year == 2019)) %>%
  group_by(region, year, month) %>%
  summarise(p = sum(passengers), .groups = "drop") %>%
  mutate(p = p / days_in(year, month)) %>%
  group_by(region, year) %>%
  mutate(idx = p / mean(p)) %>%
  ungroup()
d2_demand_avg <- d2_demand %>%
  group_by(region, month) %>%
  summarise(idx = mean(idx), lo = min(idx), hi = max(idx), .groups = "drop")

# Does the same pattern come back every year? Average correlation between the 12-month
# patterns of every pair of years (1 = identical every year), plus the busiest and quietest month.
d2_repeat <- bind_rows(lapply(D2_REGIONS, function(r) {
  w <- d2_demand %>% filter(region == r) %>% select(year, month, idx) %>%
    tidyr::pivot_wider(names_from = year, values_from = idx) %>% arrange(month)
  cm <- cor(as.matrix(w[, -1]))
  a <- d2_demand_avg %>% filter(region == r) %>% arrange(month)
  data.frame(region = r, r = mean(cm[upper.tri(cm)]), years = ncol(w) - 1,
             swing = sd(a$idx),                                  # typical distance of a month from the average
             peak = a$month[which.max(a$idx)], peak_pct = max(a$idx) - 1,
             low = a$month[which.min(a$idx)], low_pct = min(a$idx) - 1)
})) %>% arrange(desc(r))

# Tab 2: does supply follow demand? Flights are recorded from Jan 2025, so this uses 2025.
# Routes flown in at least 12 of the 18 recorded months (Jan 2025 - Jun 2026). Each route-month
# is compared with the route's own 2025 average, so aircraft size does not matter.
regular_routes <- routes %>%
  filter(year >= 2025, flights > 0, passengers > 0) %>%
  count(airline, airport) %>%
  filter(n >= 12)
d2_rm25 <- routes %>%
  filter(year == 2025, flights > 0, passengers > 0) %>%
  semi_join(regular_routes, by = c("airline", "airport")) %>%
  group_by(airline, airport) %>%
  mutate(pax_idx = passengers / mean(passengers),
         fl_idx = flights / mean(flights),
         transfer_share = sum(transfer) / sum(passengers + transfer)) %>%   # the route's 2025 transfer share
  ungroup()

# Supply response = % change in flights when passengers change by 1% (slope of log flights on log passengers)
# 1 = flights follow demand fully, 0 = the same flights every month
response <- function(df) unname(coef(lm(log(fl_idx) ~ log(pax_idx), data = df))[2])
d2_response <- bind_rows(
  d2_rm25 %>% group_by(carrier) %>% summarise(n = n(), slope = response(pick(everything())), .groups = "drop") %>%
    mutate(region = "All regions"),
  d2_rm25 %>% filter(region %in% D2_REGIONS) %>% group_by(region, carrier) %>%
    filter(n() >= 100) %>%                                      # enough route-months (100+)
    summarise(n = n(), slope = response(pick(everything())), .groups = "drop")
) %>% mutate(region = factor(region, levels = c("All regions", D2_REGIONS)))
resp_of <- function(r, c) d2_response$slope[d2_response$region == r & d2_response$carrier == c]

# Groups shown in the scatter plot (tab 2) and in the checks (tab 4)
D2_SCATTER_GROUPS <- c("Korean LCC (all regions)", "Korean full-service (all regions)",
                       "Foreign airlines (all regions)", "Korean full-service, Americas")
D2_GROUP_COLORS <- c("Korean LCC (all regions)" = "#E76F51", "Korean full-service (all regions)" = "#264653",
                     "Foreign airlines (all regions)" = "#A8B5BF", "Korean full-service, Americas" = "#457B9D")
scatter_group <- function(g) switch(g,
                                    "Korean LCC (all regions)" = d2_rm25 %>% filter(carrier == "Korean LCC"),
                                    "Korean full-service (all regions)" = d2_rm25 %>% filter(carrier == "Korean full-service"),
                                    "Foreign airlines (all regions)" = d2_rm25 %>% filter(carrier == "Foreign airlines"),
                                    "Korean full-service, Americas" = d2_rm25 %>% filter(carrier == "Korean full-service", region == "Americas"))

# Same region, different airline types (removes the region / distance difference)
d2_region_table <- local({
  regs <- c("Japan", "Southeast Asia", "China", "Northeast Asia", "Europe", "Americas")
  out <- data.frame(Region = regs)
  for (c in D2_CARRIERS) out[[c]] <- vapply(regs, function(r) {
    v <- resp_of(r, c); if (length(v) == 0) "–" else sprintf("%.2f", v) }, character(1))
  out
})

# Monthly totals of a region and airline type (all routes added up)
d2_monthly <- function(r, c, years = 2025) {
  routes %>%
    filter(region == r, carrier == c, year %in% years) %>%
    group_by(year, month) %>%
    summarise(passengers = sum(passengers), transfer = sum(transfer),
              flights = sum(flights), .groups = "drop") %>%
    mutate(share = transfer / (passengers + transfer))
}

# Tab 3: why three airline types? Share of passengers who change planes at Incheon, 2025
d2_transfer_type <- routes %>%
  filter(year == 2025, region %in% D2_REGIONS) %>%
  group_by(region, carrier) %>%
  summarise(share = sum(transfer) / sum(passengers + transfer), flights = sum(flights), .groups = "drop") %>%
  filter(flights >= 2000)
d2_transfer_all <- routes %>% filter(year == 2025) %>% group_by(carrier) %>%
  summarise(share = sum(transfer) / sum(passengers + transfer), .groups = "drop")
D2_AM_FSC_FLIGHT_SHARE <- with(routes %>% filter(year == 2025, region == "Americas"),
                               sum(flights[carrier == "Korean full-service"]) / sum(flights))

# Tab 3: transfer passengers as a buffer. Passengers per flight, as an index (1.00 = the year's
# average), counting (a) only passengers who start or end at Incheon, (b) also transfer passengers.
buffer_stats <- function(r, c) {
  m <- d2_monthly(r, c, 2025)
  if (nrow(m) < 12 || sum(m$flights) < 2000) return(NULL)
  od <- m$passengers / m$flights; all <- (m$passengers + m$transfer) / m$flights
  data.frame(region = r, carrier = c, month = m$month,
             od_idx = od / mean(od), all_idx = all / mean(all),
             sd_od = sd(od / mean(od)), sd_all = sd(all / mean(all)),
             corr = cor(m$passengers, m$transfer), flights = sum(m$flights))
}
d2_buffer <- bind_rows(lapply(D2_REGIONS, function(r) bind_rows(lapply(D2_CARRIERS, function(c) buffer_stats(r, c)))))
d2_buffer_summary <- d2_buffer %>% distinct(region, carrier, sd_od, sd_all, corr, flights) %>%
  mutate(label = paste(region, "·", carrier),
         removed = 1 - sd_all / sd_od)                         # share of the monthly swing that transfers remove
buf_of <- function(r, c) d2_buffer_summary[d2_buffer_summary$region == r & d2_buffer_summary$carrier == c, ]

D2_SHARE_YEARS <- c(2018, 2019, 2023, 2024, 2025)
d2_share <- function(r, c) d2_monthly(r, c, D2_SHARE_YEARS)

# Tab 4: checks
# (a) Holiday months (Lunar New Year: Jan/Feb, Chuseok 2025: Oct) left out
# (b) All routes added up per month, so months in which a route paused (0 flights) also count
d2_checks <- bind_rows(lapply(D2_SCATTER_GROUPS, function(g) {
  sub <- scatter_group(g)
  agg <- (if (g == "Korean full-service, Americas") d2_monthly("Americas", "Korean full-service")
          else routes %>% filter(year == 2025, carrier == sub$carrier[1]) %>% group_by(month) %>%
            summarise(passengers = sum(passengers), flights = sum(flights), .groups = "drop")) %>%
    mutate(pax_idx = passengers / mean(passengers), fl_idx = flights / mean(flights))
  data.frame(group = g,
             check = c("Main result (route by route)", "Without Jan, Feb, Oct (holidays)",
                       "All routes added up (paused months count)"),
             slope = c(response(sub), response(sub[!sub$month %in% c(1, 2, 10), ]), response(agg)))
}))
d2_checks$group <- factor(d2_checks$group, levels = D2_SCATTER_GROUPS)
d2_checks$check <- factor(d2_checks$check, levels = unique(d2_checks$check))

# Tab 1: size of the season as "busiest month / quietest month", and the busy (+10% or more) and quiet (-10% or less) months
d2_month_ranges <- function(m) {
  if (length(m) == 0) return("none")
  if (length(m) == 12) return("all year")
  in_set <- 1:12 %in% m
  starts <- which(in_set & !in_set[c(12, 1:11)])          # first month of each run (wrapping Dec -> Jan)
  vapply(starts, function(st) {
    en <- st; while (in_set[en %% 12 + 1] && en %% 12 + 1 != st) en <- en %% 12 + 1
    if (en == st) month.abb[st] else paste0(month.abb[st], "–", month.abb[en])
  }, "") |> paste(collapse = ", ")
}
d2_season <- d2_demand_avg %>%
  group_by(region) %>%
  summarise(ratio = max(idx) / min(idx),
            busy = d2_month_ranges(month[idx >= 1.10]), quiet = d2_month_ranges(month[idx <= 0.90]),
            peak = month[which.max(idx)], peak_pct = max(idx) - 1,
            low = month[which.min(idx)], low_pct = min(idx) - 1, .groups = "drop") %>%
  left_join(d2_repeat %>% select(region, r, years), by = "region") %>%
  arrange(desc(ratio))

# Tab 2: which region x airline-type groups have too few route-months to show (fewer than 100)
d2_rm_counts <- d2_rm25 %>% filter(region %in% D2_REGIONS) %>% count(region, carrier)
d2_left_out <- d2_rm_counts %>% filter(n < 100)
# Korean LCCs to the Americas are mostly one airline (Air Premia, code YP)
d2_lcc_am <- d2_rm25 %>% filter(region == "Americas", carrier == "Korean LCC")
D2_YP_SHARE <- mean(d2_lcc_am$airline_code == "YP")

# Tab 4, check (c): does the buffer also show in January-June 2026 (outside 2025)?
buffer_half <- function(y, months) {
  m <- routes %>% filter(region == "Americas", carrier == "Korean full-service", year == y, month %in% months) %>%
    group_by(month) %>% summarise(p = sum(passengers), t = sum(transfer), f = sum(flights), .groups = "drop")
  od <- m$p / m$f; all <- (m$p + m$t) / m$f
  data.frame(period = sprintf("%s %d", if (length(months) == 12) "Jan–Dec" else "Jan–Jun", y),
             sd_od = sd(od / mean(od)), sd_all = sd(all / mean(all)))
}
d2_buffer_check <- bind_rows(buffer_half(2025, 1:12), buffer_half(2025, 1:6), buffer_half(2026, 1:6))

# Tab 3 (main): does adding transfer passengers make total demand steadier? Passengers per day, every year we have
# (no flight counts needed, so 2018-2025). Swing = SD of the monthly index; quiet = Jan-Mar vs the year's average month.
d2_total_year <- function(r, c) {
  routes %>%
    filter(region == r, carrier == c, year %in% D2_SHARE_YEARS) %>%
    group_by(year, month) %>%
    summarise(l = sum(passengers), t = sum(transfer), .groups = "drop") %>%
    mutate(l = l / days_in(year, month), a = l + t / days_in(year, month)) %>%
    group_by(year) %>%
    filter(n() == 12, sum(l) > 0) %>%
    summarise(sd_l = sd(l / mean(l)), sd_a = sd(a / mean(a)),
              q_l = mean((l / mean(l))[month %in% 1:3]) - 1, q_a = mean((a / mean(a))[month %in% 1:3]) - 1,
              .groups = "drop")
}
d2_tot_am <- d2_total_year("Americas", "Korean full-service")
# Tab 3 ("Why only the Americas?"): the same 5-year comparison for every region and airline type.
# removed = share of the month-to-month swing that disappears when transfer passengers are added.
d2_total_all <- bind_rows(lapply(D2_REGIONS, function(r) bind_rows(lapply(D2_CARRIERS, function(c) {
  d <- d2_total_year(r, c)
  pax <- sum(routes$passengers[routes$region == r & routes$carrier == c & routes$year %in% d$year] +
               routes$transfer[routes$region == r & routes$carrier == c & routes$year %in% d$year]) / max(nrow(d), 1)
  if (nrow(d) < 3 || pax < 300000) return(NULL)                 # at least 3 years and 300,000 passengers a year
  data.frame(region = r, carrier = c, years = nrow(d), sd_l = mean(d$sd_l), sd_a = mean(d$sd_a))
})))) %>% mutate(removed = 1 - sd_a / sd_l, label = paste(region, "·", carrier))


# Key numbers used in the text
d2_key <- local({
  b <- buf_of("Americas", "Korean full-service")
  s <- d2_share("Americas", "Korean full-service")
  list(resp_lcc = resp_of("All regions", "Korean LCC"),
       resp_fsc_am = resp_of("Americas", "Korean full-service"),
       sd_od = b$sd_od, sd_all = b$sd_all, corr = b$corr,
       tot_sd_l = mean(d2_tot_am$sd_l), tot_sd_a = mean(d2_tot_am$sd_a), tot_years = nrow(d2_tot_am),
       lcc_am = buf_of("Americas", "Korean LCC"),
       off = range(s$share[s$month %in% 1:3]), peak = range(s$share[s$month %in% 9:10]),
       off_mean = mean(s$share[s$month %in% 1:3]), peak_mean = mean(s$share[s$month %in% 9:10]),
       oct25 = s$share[s$year == 2025 & s$month == 10], sep25 = s$share[s$year == 2025 & s$month == 9],
       sep24 = s$share[s$year == 2024 & s$month == 9], oct24 = s$share[s$year == 2024 & s$month == 10])
})

# Data 2: a big, coloured question box (Explain PCA keeps its own small style)
# Magnifier icon (64 x 64 PNG) stored in the code itself, so no extra file is needed
D2_Q_ICON <- "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAIsUlEQVR42uWbfbBVVRnGf/vcc/kQVFQQCRig68clQS+IYqMTRmFhNklDWn7UZFmOVpAfqCk3jNBx0mpGSWtISxv1jyT7MK3UUccZykpKTITQFBBBPhUK4d57jn+cZ819WJ19u/ey9+nOcc/s4fDuvdd617PWej+ed92Enl8F3e0mGwQ0A+OBJmAEcJCe/Rt4A3gZeAF4Edhu3zYAZaBEH78SKRuuIcA5wD3AamCPBtLV3Q68CiwFviigHIikrw7eBz4GuAlYlzLIXcBrwBrgn3rvzZR3twA/Aiak9NUnrqL+PQBYAGyNBrEeuB+4BDgJGFqljSFAC/B54C6B4238B7gNOLyvgRAUORV4LlL6ceA8YGD0zRHAZOA04IPAFGBUlbbPBB4E2qzNtcAnzdYkfWG/fxXYa0r+CTjD3h0FXKrBrJHRi5f6bu39R4CrZDDD9X7g4ej9G02P5P85+O+YUm8D19p7U4H7utjfXd27gd8CH7H2vhBtr/u0/Wq+EsKe/74ps05LGmAYcGe0dMvAKnmEK4BPAacDM7Sk5wBLtI1K0Xe/BI5W28cCf7dnSwVAzTxEGPy10cCOlPwMLWU3XncDH5aR7E4MMVUGb5u1s10GEuBQ4El7tiTSLXeD93Hr/F/AWMkvATqimWupAmCjfh8JHKffjVUs+1gNzlfDDXp2EPBHk8/J2zuE6O4IRW0l4C1gkp7PjWb94uj7cTbYBBgN7BBgJ0ZWvRDN5lnqM7T/Xcnfo9VWkhE+3trJbfbvNUU+J9k5JtsKTLPvhgI3azmXgJkGyC59MzVl9hyI5ig2uEryaWZrltlE5ebrgwK/MMV2anA7bTDIx8cBzZn2/CjbIkk37M5YxQGhrQ9JfrPJLsjDHgREH7WBjpPSboxm2TfnRl7gMVM49t1JD4zvFLnIEvAScKDswVptp1VA/zzig8lm4G6T7Hwb4OIoggvyPcDXUgbb0+XaWMXeLJBsjslm57EKbrUApUmNrxQo64GDNZhxMm7h3Zm2jRoyCsAS4C/qeytwGDAYeF0r4+GsjeFAZW0lhaqxK/y6vfuQyT8tWb8c4hDv/3LJbrdsc1SWIEyz5f9lyX4uQDbL0ifAdFPqzmjZZh2KF4HnpcOfJZ+elzFsVaN7tcQHABslu8feWyqFdojIyMUl2aAWmJ0ZK+MX9PphVgAUgBP0+1VFfi3AcMn+oBkZIbeXAA9oPyY50Vhl67usLfYBAfGCngUCpSMLAEKc/7L+DdFfuyUmJ4rUCCshz8QkgLpSRhCLJ1ZZCn6AdEv2F4DAwqy3KA51vsGyNGSAPFsjxxWw3XQaY6s0MEyH9CDO6BKAQdYhRmm9qaAIYKRWxGablXKOq6BgoTc22G3muQZl1VEwJHsjy95me6xR73VoL9aKoGiLdNpbRe/9trht6qC/ZHvMvxeMHBksA1iSvBY8fv9o4P3N+LVnBcAuGZTDJNti+2yQAFkpAjQ2VHkawsR02hZtz93SO5MtsMksK0pCUOejDagswt3uBkJhsKPMQyVGzmw3UMr7C8Bq/W5SJ39VowVlZ4ktu44aABCIkwmixwCelU6BTV4rkjbJAoAQao4WObmCSmUHJTt5ury0FVAGPmrL/Sltx/GSPZclRXay5faBe/uZ/h/C3iQvKqrK4BMZuzWyBU8bIRsm4+wsc4F+wD/U2ZNVEo9v1oqVtT7Otf5DgvZTOhnk4VkEQX7dZAnRRLMFJXmF4TkmPzEf0M+4iA1ihQ5VUFRSKJ45QzzetsHdVXLye3NMf2NGaKH1O1ey+SabmTUAoaEH6SyBTZTsV9bxRTmCENqcoQCnDPxNtmAYFdq8A1ieR5UoNNhinT9uscEmydqAj5nCScaDn2T0+ttywQA/tkn4RF4FktDgYuvsMpuVNuMBZ6ecGOmNCw7fnxIVRy6ks2gSZI/kWR0Kbu5gkSKhGjNdz88z2qwEXG+K9KR4mVSJKC9m35L61XTWJEK1eCfw3og4Ja9VcIpthS1GRsyWImWr1MxIyS6r3bEHmQL8xtrrsDhkpMiPQIlV4wALefrhi0yx16kcfQlKL4+qQb/XChnejfaHaB8/EB2qesUOXYxTNBoOVT1m8UpidcPcQbjGFNxh0VcjsEgBiQOxWTze9zSTn9XMfYXKQYuHxPCUo0MXd1jWNy0qj4UVMN/0u1+Z4Lw8A7TQ6OWRMrcqMEGZ2S3ReYHu3m9Qoda9vD5fgIR37lIW6PWJVvNIZeAbtQDh7Gi211A5zuKkxVnAD6jU9DdQKaF3mEvbpIzuJ1RKbofY97MsAw0zHooxE80Np93X1AKEZu1F73gFcKVxBm5MRyizPEaxRFw9GqoYf1nU5nIZYa84NWkCwkGtTcBnZJtiz1HM+5Dkl0SYuNI7gSdkF2Ypjx9GpcAyQHF8M5WiaivwuypnDTdqJgfYQIJ7Xaj4I9iik+mkyjfy32cKinmSFChWmFPFG8SgbNH9VnS0xu/VAiU+Mhus+xKLPVbb4AM3eHy0Reblnbk2RL9PkyF8xqrGXd2hrnC7wuqBKWeFAwDLLEa4I9oaxSxA6E1EFaKxmJUdqf06RjHBYGN0Nsu9vWTnftzOdESsU6gLNFE5uDHG0var9U27/duieGSY3psn11vMij3uCohiL43r/wppC3ba7BWb4UXRDBfNJng+cWUNiZx9coK0ULihF6c+iykgfLubIFxRaxDydMVHRUFXGgiTtOXiAxZ1CcLCdyMIR0f5wrdSQJgcgXBZPYFwTATC9SkgnKBYJD7vVDcgrOsFCHPrCYTmCIQFKSBMqXcQ1ndRyHEQPAe5lDq4ilbXcBBaU0A4KQLh9HoD4bVugDDV8pZl1MkVBve+CIT59jyxRGqxJWfUIwgbDITrLFQPafQtdP7xB/UIwrERCK32znEiUkpKzalXECZEjNEzwK9F0MTnDKjnlfBiFWKmxL5/A1mXV4Md9lpEhbFeQaUoE/5gs/AOpDk3buQ2wlYAAAAASUVORK5CYII="
d2_question <- function(text) div(class = "d2-question",
                                  img(src = D2_Q_ICON, class = "d2-q-icon", alt = ""),
                                  span(class = "d2-q-text", paste0("Q. ", text)))
d2_why <- function(...) div(class = "d2-why", ...)

# Explain PCA building blocks: question -> answer -> graph + "what this shows" -> what we learned
xp_question <- function(text) div(class = "xp-question", text)
xp_answer   <- function(...) div(class = "xp-answer", ...)
xp_reading  <- function(...) div(class = "xp-reading", span(class = "xp-label", "What this graph shows"), ...)
xp_learned  <- function(...) div(class = "xp-learned", span(class = "xp-label", "What we learned"), ...)

# 3. USER INTERFACE ------------------------------------------
ui <- page_navbar(
  title = "Chipmunk", id = "nav",
  theme = bs_theme(
    version = 5, bootswatch = "flatly",
    primary = "#8B5E3C", success = "#8B5E3C", danger = "#E76F51", info = "#7A5C45",   # chipmunk brown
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
      border: 1px solid #E5D8CA; border-radius: 10px;
    }
    .d1-method-details summary { cursor: pointer; font-weight: 650; }
    .d1-method-details p { margin-top: 12px; }
    .d1-method-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
      gap: 12px; margin-top: 14px;
    }
    .d1-method-grid > div { padding: 12px; background: #FBF8F4; border-radius: 8px; }
    .d1-example-table { margin-top: 12px; }
    .pca-flow {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px; margin: 10px 0;
    }
    .pca-flow > div {
      padding: 10px 12px; background: #FBF8F4; border-left: 4px solid #8B5E3C;
      border-radius: 8px; font-size: 0.92rem;
    }
    .pca-flow .step-tag { display: block; color: #8B5E3C; font-weight: 700; font-size: 0.8rem; }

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
    body { background: #F8F4EF; }
    .card {
      border: none; border-radius: 14px;
      box-shadow: 0 2px 10px rgba(92, 58, 33, 0.08);
    }
    .card-header {
      background: #FFFFFF; font-weight: 650;
      border-bottom: 1px solid #EADFD3; border-left: 5px solid var(--bs-primary);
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
    .xp-answer { background: #F3EAE0; border-left: 6px solid #8B5E3C; border-radius: 10px;
                 padding: 14px 18px; margin: 6px 0 18px; font-size: 1.15rem; font-weight: 650; color: #4A3222; }
    .xp-reading { background: #FBF8F4; border: 1px solid #E5D8CA; border-radius: 10px;
                  padding: 12px 16px; margin: 8px 0 22px; }
    .xp-learned { background: #FAF1E4; border-left: 6px solid #C9A27E; border-radius: 10px;
                  padding: 14px 18px; margin-top: 8px; font-size: 1.05rem; color: #4A3222; }
    .xp-label { display: block; font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
                letter-spacing: 0.06em; margin-bottom: 6px; }
    .xp-reading .xp-label { color: #7A5C45; }
    .xp-learned .xp-label { color: #8B5E3C; }
    .xp-reading ul, .xp-learned ul { margin-bottom: 0; padding-left: 1.2rem; }
    .xp-findings { font-size: 1.08rem; color: #4A3222; margin: 4px 0 0; padding-left: 1.4rem; }
    .xp-findings li { margin-bottom: 6px; }
    .xp-legend { font-size: 0.9rem; color: #576574; margin-bottom: 6px; }

    .d2-headline { font-size: 1.15rem; font-weight: 650; color: #4A3222; margin: 6px 0 4px; }
    .d2-title { font-size: 2rem; font-weight: 800; color: #4A3222; line-height: 1.25; margin: 4px 0 8px; }
    .d2-subtitle { font-size: 1.05rem; color: #576574; margin-bottom: 4px; }
    .d2-question {
      display: flex; align-items: center; gap: 12px;
      font-size: 1.3rem; font-weight: 750; color: #1F2D3A; background: #FFFFFF;
      border: 2px solid #1F2D3A; border-radius: 12px; padding: 12px 18px; margin: 4px 0 18px;
    }
    .d2-q-icon { width: 30px; height: 30px; flex-shrink: 0; }
    .d2-why { background: #FBF8F4; border-left: 4px solid #7A5C45; border-radius: 8px;
              padding: 10px 14px; margin: 6px 0 12px; color: #4A3222; }
    .d2-why b { color: #7A5C45; }
    .d2-tab-insight { border: 2px solid #C9A27E; background: #FBF6EF; }
    .d2-insight { border: 2px solid #C9A27E; background: #FBF6EF; margin-top: 18px; }
    .d2-insight .card-header { background: #FAF1E4; border-left-color: #C9A27E; font-size: 1.1rem; }
    .d2-insight-headline { font-size: 1.2rem; font-weight: 650; color: #4A3222; margin: 4px 0 14px; }

    .cat-badge {
      display: inline-block; padding: 2px 10px; border-radius: 999px;
      color: #FFFFFF; font-size: 0.85rem; font-weight: 600;
    }
  
    /* Data 1: its sub-tabs look like the pill tabs of the other tabs */
    .d1-app #d1tabs.nav { border-bottom: none; gap: 6px; margin: 14px 0 12px; flex-wrap: wrap; }
    .d1-app #d1tabs .nav-link { border: none; border-radius: 999px; color: var(--bs-primary); padding: 7px 16px; font-weight: 600; }
    .d1-app #d1tabs .nav-link:hover { background: #F3EAE0; }
    .d1-app #d1tabs .nav-link.active { background: var(--bs-primary); color: #FFFFFF; }
    .d1-app #d1tabs .nav-link[data-value='rec'] { border: 2px solid var(--bs-primary); }
    .d1-app .nav-pills .nav-link.active, .d1-app .nav-pills .show > .nav-link { background: var(--bs-primary); color: #FFFFFF; }
    .d1-app .nav-pills .nav-link { color: #4A3222; }
    .d1-app .tab-content { background: #FFFFFF; border-radius: 14px; box-shadow: 0 2px 10px rgba(92, 58, 33, 0.08); padding: 6px 22px 18px; }
    .d1-app .tab-content .tab-content { box-shadow: none; padding: 0; }
")),
                     # Data 1 (pre_final_final): its own styles, limited to the Data 1 tab (.d1-app), and its scripts
                     includeCSS(file.path(D1_DIR, "d1_style.css")),
                     tags$style(HTML(V8_CSS)),
                     tags$style(HTML("a.v8-go { display:inline-block; border:1px solid #17181c; border-radius:999px; padding:1px 12px; font-size:13px; font-weight:700; color:#17181c; background:#fff; cursor:pointer; text-decoration:none; margin:2px 4px 2px 0; }
      a.v8-go:hover { background:#17181c; color:#fff; text-decoration:none; } .svc-bar a.v8-go { color:#fff; background:transparent; border-color:#d9dbe0; margin-right:8px; } .svc-bar a.v8-go:hover { background:#fff; color:#17181c; }
      .f1-warn { background:#fff7e0; border:1px solid #f0c060; border-radius:10px; padding:8px 12px; font-size:14.5px; margin:8px 0; }
      .f1-look { font-size:14px; color:#3b3f47; background:#f5f6f8; border-radius:10px; padding:8px 12px; margin:6px 0; }
      i.fit { display:inline-block !important; width:8px; height:8px; border-radius:50%; margin-left:5px; vertical-align:1px; padding:0 !important; border:none !important; }
      i.fit-강함 { background:#e0662a; } i.fit-보통 { background:#f3c6ad; } i.fit-약함 { background:transparent; box-shadow: inset 0 0 0 1.5px #9aa0aa; }
      .v8 .aflow { display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; margin:10px 0; } .v8 .aflow > div { flex:1; min-width:140px; border:1px solid #e2e4e8; border-radius:12px; padding:10px 12px; font-size:14px; }
      .v8 .aflow b { display:block; font-size:19px; } .v8 .aflow .arr { align-self:center; color:#9aa0aa; font-size:20px; }")),
                     tags$script(HTML("document.addEventListener('toggle', function(e){ if (window.jQuery) jQuery(e.target).trigger(e.target.open ? 'shown' : 'hidden'); }, true);")),
                     tags$script(HTML("$(document).on('shown.bs.tab', '.proc-nav a', function(){ var t = $('.proc-nav').offset().top - 10; if (window.scrollY > t) window.scrollTo({top: t, behavior: 'auto'}); });")),
                     tags$script(HTML("document.addEventListener('click', function(e){ var a = e.target.closest('a.v8-go'); if (!a || !window.Shiny) return; e.preventDefault(); Shiny.setInputValue('v8_go', a.getAttribute('data-go'), {priority: 'event'}); });
      $(document).on('shiny:connected', function(){ Shiny.addCustomMessageHandler('v8scroll', function(id){ setTimeout(function(){ var el = id === 'top' ? null : document.getElementById(id); if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'}); else window.scrollTo({top: 0, behavior: 'smooth'}); }, 400); }); });"))
  ),
  
  # TAB 1: PCA
  nav_panel(
    "PCA", value = "pca",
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
  
  # TAB 2: DATA 1 (from pre_final_final; content unchanged, layout and colors as in the other tabs)
  nav_panel(
    "Data 1", value = "d1",
    div(
      class = "d1-app",   # Data 1 styles apply only inside this box
      card(
        h2(class = "d2-title", "How pop-like have Korean songs become?"),
        p(class = "d2-subtitle", "We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 from 2006–2025 in 18 emotions and compared them.")
      ),
      tabsetPanel(id = "d1tabs",
                  
                  # -------------------------------------------------- 1. 분석 방향과 주제
                  tabPanel("1. Direction & Topic", value = "t1",
                           h2("1. Are K-pop and Billboard songs growing closer emotionally? "),
                           sec("The question carried over from Project 2"),
                           fluidRow(
                             column(6,
                                    p("In Project 2, we looked at how the share of English lyrics in songs released in Korea has grown, and analyzed how pop-like Korean songs are becoming."),
                                    p("This project keeps the same question, but also considers the emotions the lyrics express, to look more deeply at the relationship between English lyrics and emotion."),
                                    
                                    vbox(list(c(sprintf("%.0f%% → %.0f%%", V$eng$ym[1], V$eng$ym[20]), "English share of lyrics (2006 → 2025)"),
                                              c(sprintf("%s → %s", pc(res$engemo$yr[1], 0), pc(res$engemo$yr[20], 0)), "English share of emotion words")))),
                             column(6, h4("English in K-pop lyrics (yearly average)"), plotOutput("p1eng", height = 300),
                                    helpText("Red: English share of all lyrics. Blue: English share of emotion words."))),
                           
                           wellPanel(HTML("<b>Stage 1 conclusion</b> Both English lyrics and English emotion words grew in Korean songs. → Then did the <b>emotions</b> songs express also come to resemble pop songs?")),
                           
                           sec("Two analyses"),
                           fluidRow(
                             column(6, wellPanel(h4("Emotion analysis", style = "margin-top:0"),
                                                 p("We counted the emotion words in lyrics into 18 emotions (Hu & Downie classification) and built emotion shares for each song. We look at how different the emotion mix of K-pop and pop songs is (the emotion distribution gap) and at the role of English lyrics."),
                                                 p(class = "note", "Steps ①–③"))),
                             column(6, wellPanel(h4("Scene analysis", style = "margin-top:0"),
                                                 p(HTML(paste0("From the Korean words in the lyrics, we found the scenes songs depict (11 scenes, such as ", scn_en("이별의 아픔"), " and ", scn_en("자기 주장·당당함"), ") with TF-IDF + NMF. We look at which scenes' songs grew or shrank and how that changed the emotion distribution gap."))),
                                                 p(class = "note", "Steps ④–⑥")))),
                           
                           
                           sec("Data"),
                           tableOutput("p1data"),
                           p(HTML(sprintf("The analysis covers <b>%s</b> Melon K-pop songs and <b>%s</b> Billboard songs. We removed foreign pop songs that charted on Melon and songs with no emotion words at all.",
                                          format(res$n[["M"]], big.mark = ","), format(res$n[["B"]], big.mark = ",")))),
                           
                           sec("Data resources: preprocessing and dictionaries by analysis"),
                           p(class = "note", "Choose an analysis to see its preprocessing steps together with its data resources (the emotion dictionary or the scene categories)."),
                           radioButtons("dictview", NULL, inline = TRUE, selected = "emo",
                                        choiceNames = list(tagList(tags$b("Emotion analysis"), tags$small("18 emotions and the emotion dictionary")),
                                                           tagList(tags$b("Scene analysis"), tags$small("Scene categories"))),
                                        choiceValues = c("emo", "scene")),
                           conditionalPanel("input.dictview == 'emo'", div(class = "prep emo-prep",
                                                                           h4(class = "prep-h", span(class = "n", "1"), "Preprocessing"),
                                                                           step_cards(EMO_STEPS),
                                                                           h4(class = "prep-h", span(class = "n", "2"), "Two corrections"),
                                                                           p("Simply counting emotion words causes two problems, so the same corrections were applied to every result of the emotion analysis."),
                                                                           fix_cards(res$corr$max_rep$n),
                                                                           p(class = "note", "The ‘How it was calculated’ notes in each section do not repeat these corrections."),
                                                                           h4(class = "prep-h", span(class = "n", "3"), "Data resource: 18 emotions and the emotion dictionary"),
                                                                           p(class = "note", "We followed the music emotion classification of Hu & Downie (2010). Korean and English words were collected separately for each emotion, so Korean and English lyrics are counted in the same 18 emotions. The Korean lyric words are shown as they are, in Korean."),
                                                                           uiOutput("p1dict_cards"))),
                           conditionalPanel("input.dictview == 'scene'", div(class = "prep scene-prep",
                                                                             h4(class = "prep-h", span(class = "n", "1"), "Preprocessing"),
                                                                             p(class = "note", "We used the same Melon K-pop songs as the emotion analysis, but found the scenes songs depict from all Korean words in the lyrics rather than emotion words."),
                                                                             step_cards(SC_STEPS, "sc"),
                                                                             h4(class = "prep-h", span(class = "n", "2"), "Data resource: 11 scene categories"),
                                                                             p(class = "note", "Songs with this dominant scene = number of songs in which this scene has the largest share of the 11 scenes (all 20 years, 2006–2025, out of 1,623 K-pop songs). Top words = the 10 words with the largest weight in that scene (Korean lyric words, shown as they are). Scene names were translated, with the original Korean name in parentheses."),
                                                                             uiOutput("p1scene_cards"))),
                           
                           br()),
                  
                  # -------------------------------------------------- 2. 인사이트
                  tabPanel("2. Insights", value = "t2",
                           br(),
                           div(class = "insight-box",
                               div(class = "lab", "The final insight from this analysis"),
                               div(class = "head", "Over the past 20 years, K-pop's emotions have moved closer to pop songs."),
                               div(class = "insrow", div(class = "tg", "Emotion", tags$small("①–③")),
                                   tags$ul(tags$li("It is not that Korean lyrics came to resemble pop songs."),
                                           tags$li(HTML("The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.")))),
                               div(class = "insrow", div(class = "tg", "Scene", tags$small("④–⑤")),
                                   tags$ul(tags$li(HTML(paste0(scn("이별"), " songs, whose emotions differ most from pop, <b>shrank.</b>"))),
                                           tags$li(HTML(paste0("Within the same scene, <b>English grew.</b> ", scn("당당함"), " songs came to sing ", emo("신남"), "·", emo("자신감"), " in English.")))))),
                           tag_legend(),
                           sec("Answers from the six sub-topics"),
                           h4("Emotion analysis (Steps ①–③)"),
                           tableOutput("sumtab"),
                           h4("Scene analysis (Steps ④–⑥)"),
                           tableOutput("sc_sumtab"),
                           div(class = "diff-note", HTML(paste0("<b>How the two analyses differ</b> ", SC_DIFF))),
                           sec("Conclusion"),
                           wellPanel(HTML("<b>How pop-like have Korean songs become?</b><br>",
                                          "① English lyrics grew, ② the emotion mix moved toward Billboard accordingly (Billboard stayed put), and ",
                                          "③ because English lyrics differ from Korean lyrics in emotion mix, the gap with Billboard narrowed in 10 emotions as their share grew. The Korean lyrics themselves stayed the same.<br><br>",
                                          "<b>So the relationship between the two charts is closer to ‘grafting’ than to ‘convergence’.</b> ",
                                          "K-pop attached English lyrics carrying different emotions from its Korean lyrics, while leaving the Korean lyrics themselves as they were. ",
                                          "As a result, a single K-pop song now carries both Billboard's emotions and the emotions of Korean songs.")),
                           wellPanel(HTML(paste0("<b>Seen through scenes</b> ", scn("이별"), " songs, which had more ", emo("슬픔"), " than pop songs, shrank (④), and within the same scene English grew; the ", scn("당당함"), " scene is the clearest case (⑤). ",
                                                 "But not every emotion moved closer. ", emo("몽환"), " actually came to exceed pop songs, and half of that came from ", scn("자연·풍경"), " songs (⑥)."))),
                           div(class = "limits",
                               h4("Limitations and open questions"),
                               div(class = "insrow", div(class = "tg", "Emotion", tags$small("①–③")),
                                   tags$ul(tags$li(HTML(paste0("<b>Open question</b> ", emo("희망"), "·", emo("진심"), " remain lower than in Billboard even when sung in English. This gap, which language does not explain, is a distinctive trait left in K-pop."))))),
                               div(class = "insrow", div(class = "tg", "Scene", tags$small("④–⑥")),
                                   tags$ul(
                                     tags$li(HTML(paste0("<b>It does not prove causes.</b> Contributions in the scene analysis are a calculation that splits the narrowed gap. The decline of ", scn("이별"), " songs and the rise of English happened together in the same period."))),
                                     tags$li(HTML("<b>We compared the first and last periods.</b> The scene analysis compared 2006–10 with 2021–25. Chaining in the middle periods gives the same two major factors (scene mix, English share within scenes), but their order of size depends on how the split is done.")),
                                     tags$li(HTML("<b>Scenes were found from Korean words and named by the team.</b> Each song uses only one dominant scene.")))),
                               HTML("<a class='v8-go' data-go='apx4'>More on the limits of the scene analysis (Appendix 4) →</a>")),
                           div(class = "svc-link",
                               h3("Applying the conclusions → Service"),
                               p("We built recommendation features using both analyses. ‘Each scene carries different emotions’ from the scene analysis is used in Feature 1, and ‘English and Korean lyrics differ in emotion mix’ from the emotion analysis is used in Feature 2. Both features show the best top 5 K-pop songs, and each card can be played right away on YouTube."),
                               div(class = "fn", span(class = "k", "Feature 1"), span(HTML("<b>(Find by scene and emotion)</b> : Choose a scene in the song and the emotion you want to feel, and it picks the 5 K-pop songs of that scene with the strongest chosen emotion."))),
                               div(class = "fn", span(class = "k k2", "Feature 2"), span(HTML("<b>(Find by a pop song you like)</b> : Choose a Billboard song, and it finds the 5 K-pop songs with the most similar emotion mix, and shows whether that similarity comes from the English or the Korean lyrics."))),
                               actionButton("goto_rec", "Open recommendations →")),
                           br()),
                  
                  # -------------------------------------------------- 3. 분석 과정
                  tabPanel("3. Analysis Process", value = "t3",
                           br(),
                           helpText("We checked six things in order. ①–③ are the emotion analysis, ④–⑥ are the scene analysis. Click a sub-topic in the list on the left."),
                           div(class = "proc-nav", navlistPanel(id = "proc", widths = c(3, 9), well = TRUE,
                                                                "Emotion analysis",
                                                                tabPanel("① Korean songs' emotions are coming to resemble pop songs' emotions",
                                                                         h3("① Korean songs' emotions are coming to resemble pop songs' emotions"),
                                                                         wellPanel(class = "lead-box", HTML(paste0("<b>What we confirmed</b><br>",
                                                                                                                   "The distance between the average emotion mixes of the two charts decreased significantly over 20 years. And the side that moved was <b>K-pop</b>; Billboard stayed put."))),
                                                                         sec("①-1. The emotion mixes of the two charts grew closer"),
                                                                         fluidRow(
                                                                           column(6, h4("Distance between the K-pop average and the Billboard average, by year"),
                                                                                  actionButton("cv_dist", "Distance between the two averages"), actionButton("cv_each", "Trend lines for K-pop and Billboard"),
                                                                                  conditionalPanel("output.cvmode == 'each'", selectInput("cvemo", "Choose an emotion", choices = E, selected = "Gleeful", width = 220)),
                                                                                  plotOutput("a2conv0", height = 280), helpText(textOutput("cvhelp"))),
                                                                           column(6, ins(c(sprintf("The distance between the two charts' average emotion mixes decreased by <b>%s</b> per decade (%s).", num(cv$full["slope"]), pval(cv$full["p"])),
                                                                                           "On the surface, K-pop seems to be growing emotionally closer to pop songs. We checked whether this comes from real emotional change or from another variable that moved along with it.")),
                                                                                  how(steps = c(paste("For each year we took the average emotion shares of K-pop songs and of Billboard songs, and computed the distance between the two averages.", TXT$cos),
                                                                                                "Yearly K-pop average share (red) and Billboard average share (blue); the dashed lines are their linear trend lines. When the two lines get closer, the gap between the charts in that emotion has narrowed.")))),
                                                                         sec("①-2. Who moved closer: K-pop moved"),
                                                                         fluidRow(
                                                                           column(6, h4("Distance to the other chart's 20-year average"), plotOutput("movplot", height = 300),
                                                                                  helpText("Red: K-pop's yearly average → Billboard's 20-year average. Blue: Billboard's yearly average → K-pop's 20-year average."),
                                                                                  h4("How to read the chart"),
                                                                                  tags$ul(tags$li("We fixed one chart's 20-year average as a target and looked at how much closer the other chart gets to it each year."),
                                                                                          tags$li("If only K-pop's line falls, K-pop moved closer; if both fall, they moved toward each other."))),
                                                                           column(6, uiOutput("movins"))),
                                                                         wellPanel(HTML("<b>Next question</b> Convergence happened. But what changed in K-pop lyrics to bring it closer? → to ②")),
                                                                         br()),
                                                                
                                                                tabPanel("② The English share is a major pathway linked to emotional change",
                                                                         h3("② The English share is a major pathway linked to emotional change"),
                                                                         wellPanel(class = "lead-box", HTML(paste0("<b>What we confirmed</b><br>",
                                                                                                                   "The English share may act as a <b>mediator</b> explaining the relationship between time and emotion mix. The English share rose over time, and when we control for it, 5 of the 12 emotion changes over time are no longer significant. So the English share is a <b>major pathway</b> linked to the change in emotion mix over time.<br>When we set only the mixing ratio back to its 2006 level, ",
                                                                                                                   "<b>about 72%</b> of the distance narrowed over 20 years turned out to come from the growing share of English."))),
                                                                         sec("②-1. The English share of lyrics may act as a mediator"),
                                                                         fluidRow(
                                                                           column(6,
                                                                                  p("One of the pathways through which K-pop's emotion mix changed over 20 years goes through ", tags$b("the English share of lyrics"), "."),
                                                                                  tags$ol(
                                                                                    tags$li(HTML(sprintf("<b>Time → English share</b>: the English share of K-pop lyrics rose by <b>%+.1f%%p</b> per decade (%.0f%% → %.0f%%).", V$eng$slope, V$eng$ym[1], V$eng$ym[20]))),
                                                                                    tags$li(HTML(sprintf("<b>English share → emotion mix</b>: English words are counted with the English emotion dictionary, and English lyrics express different emotions from Korean lyrics. The English share is significantly related to <b>%d</b> of the 18 emotions.", V$eng$nsig)))),
                                                                                  uiOutput("engwhy"),
                                                                                  p("In other words, the English share is a ", tags$b("major pathway"), " linking time and emotional change. As time passed, English lyrics grew, and the added English lyrics shifted K-pop's emotion mix toward pop songs."),
                                                                                  p("So in ②-2 below we calculate ", tags$b("what would have happened if the English share had not grown"), ", to measure how much of the convergence was due to English lyrics."))),
                                                                         sec("②-2. What if the English share had not grown?"),
                                                                         p("The emotion mix of a K-pop song can be written as follows. This is not an assumption; it is ", tags$b("simply ‘mixing’ written as a formula"), "."),
                                                                         wellPanel(HTML("Overall K-pop emotions &nbsp;=&nbsp; <b>English share</b> × (emotions of the English part) &nbsp;+&nbsp; (1 − <b>English share</b>) × (emotions of the Korean part)")),
                                                                         p("So, keeping the English and Korean parts as they are, we ", tags$b("set only the mixing ratio back to its 2006–2010 level (10%)"), " and measured the distance to Billboard again."),
                                                                         fluidRow(
                                                                           column(7, h4("Distance to Billboard: actual vs English share fixed at 10%"), plotOutput("cfplot", height = 330),
                                                                                  helpText("Lower means more similar to Billboard. Gray corresponds to ‘if English had not grown’."),
                                                                                  h4("Numbers by period"), tableOutput("cftab")),
                                                                           column(5, uiOutput("cfins"))),
                                                                         wellPanel(HTML("<b>Next question</b> The channel of convergence was English lyrics. Then what emotions do those English lyrics express? → to ③")),
                                                                         br()),
                                                                tabPanel("③ English lyrics carry different emotions from Korean lyrics",
                                                                         h3("③ English lyrics carry different emotions from Korean lyrics"),
                                                                         wellPanel(class = "lead-box", HTML(paste0("<b>What we confirmed</b><br>",
                                                                                                                   "K-pop's English lyrics and Korean lyrics have <b>different emotion mixes</b>. Gleeful is 7.5% in the English part but 1.2% in the Korean part; conversely, Glad is 8.5% in Korean but 2.2% in English. ",
                                                                                                                   "<b>Because English and Korean lyrics express different emotions</b>, the song's overall emotion shifts when the mixing ratio changes."))),
                                                                         sec("③-1. How much English is in the lyrics expressing each emotion?"),
                                                                         wellPanel(HTML("<b>This chart is based on ‘emotion’.</b> We fix one emotion and look at what % of its emotion words are English.<br>",
                                                                                        "Share = (value of the emotion's <b>English</b> words) ÷ (value of the emotion's <b>Korean + English</b> words) &nbsp;→&nbsp; e.g. <b>‘English share among Romantic words’</b><br>",
                                                                                        "Each bar has a different denominator, so the 18 bars do not add up to 100%.")),
                                                                         fluidRow(
                                                                           column(6, h4("English share of K-pop emotion words (by emotion)"), plotOutput("emshare", height = 480),
                                                                                  helpText("Dashed line = English share across all 18 emotions. Emotions to the right of the line are expressed in English more than average.")),
                                                                           column(6, uiOutput("emshareins"))),
                                                                         sec("③-2. English and Korean lyrics differ in emotion mix"),
                                                                         wellPanel(HTML("<b>The basis differs from ③-1.</b> ③-1 is based on ‘emotion’ (English share among Romantic words); here it is based on ‘language’ (Romantic share among all English emotion words)."),
                                                                                   uiOutput("ratiocmp")),
                                                                         fluidRow(
                                                                           column(7, h4("Comparing three emotion mixes"),
                                                                                  p(class = "note", "Click the emotions to show. You can pick several; unselected emotions are grouped as ‘Other’."),
                                                                                  div(class = "chips", checkboxGroupInput("emoPick", NULL, inline = TRUE, selected = DEF7,
                                                                                                                          choiceNames = lapply(E, function(e) tagList(span(class = "dot", style = sprintf("background:%s", EPAL[[e]])), e)),
                                                                                                                          choiceValues = E)),
                                                                                  checkboxInput("dropRom", "Remove Romantic entirely and recompute the rest to 100%", FALSE),
                                                                                  plotOutput("divplot", height = 400),
                                                                                  helpText("Compare the three bands top to bottom. The same emotion has the same color in all three bands.")),
                                                                           column(5, uiOutput("divins"),
                                                                                  how(steps = c("Shares from summing all emotion-word values of each part and dividing among the 18 emotions. The 18 shares of one part (one bar) add up to 100%.",
                                                                                                "English part = only the English emotion words of K-pop lyrics; Korean part = only the Korean emotion words; Billboard = all Billboard songs.",
                                                                                                "This band chart pools all of 2006–2025. The table below uses only 2021–2025, so its numbers differ slightly.")))),
                                                                         h4("Which emotions moved as the English share grew"),
                                                                         p("For K-pop in 2021–2025, we compared the actual values with what we get when the English and Korean parts are kept as they are and only the mixing ratio is set back to the 2006–2010 level."),
                                                                         fluidRow(column(7, tableOutput("cfemotab")), column(5, uiOutput("cfemoins"))),
                                                                         how(steps = c("We applied the same calculation as ②-2 to each emotion. Only the mixing ratio was changed; the emotion mix of each part was kept.",
                                                                                       "Gap with Billboard = |share of that emotion − Billboard share|. If the actual gap is smaller than with the ratio fixed, it counts as ‘closer’.",
                                                                                       "Emotions whose gap changed by less than 0.2%p were left out of the table.")),
                                                                         sec("③-4. Robustness check: is it just because of ‘love’?"),
                                                                         p("K-pop's English emotion words are heavily concentrated on ", tags$b("love"), ". So the convergence might be an illusion created by ‘love’ in choruses rather than real emotional change. To check, we recalculated in two ways."),
                                                                         fluidRow(
                                                                           column(6, uiOutput("robins")),
                                                                           column(6, tableOutput("robtab"),
                                                                                  how(steps = c("Excluding love/사랑: forms of <code>en:love, in love, loving, loved, lover, lovers, loves, babe</code> and <code>ko:사랑…</code> were removed from both Melon and Billboard, and everything was recounted.",
                                                                                                "Excluding Romantic: Romantic was removed from the 18 emotions and everything was recalculated with 17 emotions.",
                                                                                                "Part distances (English/Korean) were computed after building the emotion mix from the sum of all word values in that part.")))),
                                                                         h4("What are the ‘English-part distance’ and ‘Korean-part distance’?"),
                                                                         p("Distances computed once over all 20 years, without splitting into periods."),
                                                                         tags$ul(
                                                                           tags$li(HTML("<b>English-part distance</b> = emotion mix of only K-pop's <b>English</b> emotion words ↔ emotion mix of all Billboard")),
                                                                           tags$li(HTML("<b>Korean-part distance</b> = emotion mix of only K-pop's <b>Korean</b> emotion words ↔ emotion mix of all Billboard"))),
                                                                         p(HTML(sprintf("They take two of the three bands compared in ③-2 and summarize the differences across 18 emotions in a single number. Lower means more similar to Billboard. In all three rows <b>the English part is closer to Billboard than the Korean part</b>, and when love and 사랑 are removed, the difference actually widens more than fourfold, to <b>%s vs %s</b>.",
                                                                                        num(res$robust$nolove$en), num(res$robust$nolove$ko)))),
                                                                         wellPanel(HTML("<b>Putting the three sub-topics together</b> gives the final insight in tab 2.<br><br>",
                                                                                        "<b>Over the past 20 years, K-pop's emotions have moved closer to pop songs.</b><br>",
                                                                                        "It is not that Korean lyrics came to resemble pop songs. The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.")),
                                                                         sec("Limitations of the emotion analysis"),
                                                                         tags$ol(
                                                                           tags$li(HTML("<b>A dictionary method cannot read context.</b> It only counts whether emotion words appear, so irony, metaphor and context are not reflected, and negations are only partly filtered.")),
                                                                           tags$li(HTML("<b>Korean and English were not counted in the same way.</b> Korean was matched by prefix including inflected forms, English only by identical words, and the two dictionaries differ in size and composition. So part of the emotional difference between English and Korean lyrics may be a difference in measurement rather than a real difference.")),
                                                                           tags$li(HTML("<b>The emotion classification was originally made for English songs.</b> Hu & Downie's (2010) 18 emotions were built for English lyrics, so they may not match Korean emotional expressions exactly.")),
                                                                           tags$li(HTML("<b>The data range is narrow.</b> We looked only at top songs of the year-end charts, so they do not represent all K-pop or pop songs, and Melon and Billboard rank songs differently. Since we looked only at lyrics, musical elements like melody and tempo are left out.")),
                                                                           tags$li(HTML("<b>Causation cannot be established.</b> This is observational data, so other factors that move English share and emotions together, like genre shifts or projects aimed at overseas markets, may exist, and they were not controlled for."))),
                                                                         br()),
                                                                
                                                                "Scene analysis",
                                                                tabPanel("Scene analysis, introduction: splitting the narrowed gap into four parts", value = "p0", sc_ui_intro(), br()),
                                                                tabPanel("④ Songs of the ‘Breakup (이별)’ scenes shrank", value = "p4", sc_ui_4(), br()),
                                                                tabPanel("⑤ English grew within the same scene: the ‘Self-Assertion (당당함)’ scene", value = "p5", sc_ui_5(), br()),
                                                                tabPanel("⑥ The opposite direction: Dreamy and the ‘Nature & Scenery (자연·풍경)’ scene", value = "p6", sc_ui_6(), br())
                           ))),
                  
                  # -------------------------------------------------- 추천 기능
                  tabPanel("Recommendations", value = "rec",
                           tabsetPanel(id = "recview", type = "hidden",
                                       # 처음 화면: 기능 고르기
                                       tabPanelBody("home",
                                                    div(class = "svc-home",
                                                        h2("How would you like to find K-pop?"),
                                                        div(class = "sub", "Choose one of the two recommendation features. Once inside, you can switch right away with the buttons at the top."),
                                                        div(class = "svc-grid",
                                                            actionButton("go_f1", class = "svc-card", label = tagList(
                                                              span(class = "k", "Feature 1"), span(class = "t", "Find by scene and emotion"),
                                                              span(class = "d", HTML(paste0("Choose a scene in the song (", scn_en("이별의 아픔"), ", ", scn_en("자연·풍경"), " …) and the emotion you want to feel (Sad, Gleeful …), and we pick the 5 K-pop songs that best match that combination."))),
                                                              span(class = "ex", HTML(paste0("e.g. ", scn_en("이별의 아픔"), " × Sad, ", scn_en("자기 주장·당당함"), " × Confident"))),
                                                              span(class = "go", "Open Feature 1 →"))),
                                                            actionButton("go_f2", class = "svc-card", label = tagList(
                                                              span(class = "k k2", "Feature 2"), span(class = "t", "Find by a pop song you like"),
                                                              span(class = "d", "Choose one Billboard song and we pick the 5 K-pop songs with the most similar emotion mix. We also show whether the similarity comes from the English or the Korean lyrics."),
                                                              span(class = "ex", "e.g. Someone Like You, Happy, Uptown Funk"),
                                                              span(class = "go g2", "Open Feature 2 →")))))),
                                       
                                       # 기능 1: 장면 + 감정 → TOP 5
                                       tabPanelBody("f1",
                                                    div(class = "svc-bar", actionLink("home1", "← Choose a feature"), span(class = "nm", "Feature 1 · Find by scene and emotion"),
                                                        span(HTML("<a class='v8-go' data-go='ar1'>How recommendations work (Appendix) →</a>"), actionButton("to_f2", "Feature 2 · Find by pop song →", class = "to2"))),
                                                    sidebarLayout(
                                                      sidebarPanel(width = 3, class = "svc-side",
                                                                   h4("What would you like to hear?"),
                                                                   span(class = "step", "① Scene in the song"),
                                                                   div(class = "chips", radioButtons("f1_scene", NULL, choiceNames = scn_en(SC_SCENES), choiceValues = SC_SCENES, selected = "이별의 아픔", inline = TRUE)),
                                                                   span(class = "step", "② Emotion you want to feel"),
                                                                   div(class = "chips", radioButtons("f1_emo", NULL, choiceNames = sc_emo_names("이별의 아픔"), choiceValues = SC_EMO, selected = "Sad", inline = TRUE)),
                                                                   helpText(HTML("Dot next to the emotion: <i class='fit fit-강함'></i> easy to find in this scene · <i class='fit fit-보통'></i> moderate · <i class='fit fit-약함'></i> rare in this scene<br>(whether the TOP 5 carry that emotion at 20%+ / 10–20% / under 10% on average)")),
                                                                   span(class = "step", "③ English share of lyrics (optional)"),
                                                                   sliderInput("f1_eng", NULL, min = 0, max = 100, value = c(0, 100), step = 5, post = "%"),
                                                                   helpText("To see only songs with mostly Korean lyrics, drag the right end to the left.")),
                                                      mainPanel(width = 9,
                                                                h2("K-pop TOP 5 picked by scene and emotion"),
                                                                uiOutput("f1_head"),
                                                                uiOutput("f1_warn"),
                                                                uiOutput("f1_cards"),
                                                                h4("Where does my TOP 5 sit among the candidates?"),
                                                                div(class = "f1-look", HTML("Each dot = a candidate song of the chosen scene. Horizontal = English share of lyrics, vertical = share of the chosen emotion. <b>Orange numbers = TOP 5 ranks</b>, dashed line = K-pop average, shaded band = chosen English share (songs outside it are faded).")),
                                                                plotOutput("f1_map", height = 400)))),
                                       
                                       # 기능 2: 빌보드 곡 → 감정이 비슷한 K-pop TOP 5
                                       tabPanelBody("f2",
                                                    div(class = "svc-bar", actionLink("home2", "← Choose a feature"), span(class = "nm", "Feature 2 · Find by a pop song you like"),
                                                        span(HTML("<a class='v8-go' data-go='a2'>How recommendations work (Appendix) →</a>"), actionButton("to_f1", "← Feature 1 · Find by scene and emotion", class = "to1"))),
                                                    sidebarLayout(
                                                      sidebarPanel(width = 3, class = "svc-side",
                                                                   # 알파벳 버튼 모양 (라디오 버튼을 글자 칸으로 보이게)
                                                                   tags$style(HTML("
          #letter .shiny-options-group { display: grid; grid-template-columns: repeat(6, 1fr); gap: 4px; }
          #letter .radio-inline { margin: 0; padding: 0; }
          #letter input { display: none; }
          #letter .radio-inline span { display: block; text-align: center; padding: 4px 0; border: 1px solid #ccc; border-radius: 4px; cursor: pointer; }
          #letter .radio-inline:has(input:checked) span { background: #2e6f8e; color: #fff; border-color: #2e6f8e; }
          #letter .radio-inline:last-child { grid-column: span 2; }
          #asong .radio { margin: 2px 0; }")),
                                                                   h4("Choose a Billboard song"),
                                                                   radioButtons("bmode", "How to find it", selected = "title",
                                                                                choices = c("Search by song title" = "title", "Find by artist's first letter" = "artist", "Pick from examples" = "ex")),
                                                                   div(class = "search-box",
                                                                       conditionalPanel("input.bmode == 'title'",
                                                                                        selectizeInput("bsong", "Enter a song title", choices = NULL, options = list(placeholder = "Type a song title"))),
                                                                       conditionalPanel("input.bmode == 'artist'",
                                                                                        tags$b("1) First letter of the artist's name"),
                                                                                        radioButtons("letter", NULL, choiceNames = c(LETTERS, "Other"), choiceValues = c(LETTERS, "기타"), selected = character(0), inline = TRUE),
                                                                                        helpText("‘Other’ = artists starting with a number or symbol (e.g. 50 Cent, 21 Savage)"),
                                                                                        conditionalPanel("input.letter && input.letter.length > 0",
                                                                                                         selectizeInput("artist", "2) Choose an artist", choices = NULL, options = list(placeholder = "Choose an artist"))),
                                                                                        uiOutput("songlist")),
                                                                       conditionalPanel("input.bmode == 'ex'",
                                                                                        p("Popular picks:"),
                                                                                        actionButton("ex1", "Someone Like You"), actionButton("ex2", "Happy"),
                                                                                        actionButton("ex3", "Uptown Funk"), actionButton("ex4", "Shape of You"))),
                                                                   div(class = "picked", tags$b("Currently selected"), textOutput("bpicked", inline = TRUE)),
                                                                   hr(), helpText("We keep only Melon K-pop songs with the same top emotion, then pick the 5 with the highest cosine similarity of the 18 emotion shares.")),
                                                      mainPanel(width = 9,
                                                                h2("The 5 K-pop songs most similar in emotion to the Billboard song"),
                                                                wellPanel(class = "lead-box", HTML(paste0(
                                                                  "<b>What this app takes from the analysis</b><br>",
                                                                  "In step ③ we saw that K-pop divides emotions between languages. So for each recommended song we also show ",
                                                                  "<b>whether the similarity comes from the English lyrics or the Korean lyrics</b>."))),
                                                                uiOutput("sel"),
                                                                h3(textOutput("rect")),
                                                                uiOutput("rec_cards"),
                                                                h3("How we picked"),
                                                                fluidRow(
                                                                  column(4, h4("Step 1 · Emotion mix of the chosen song (top 6)"), plotOutput("rec1", height = 240)),
                                                                  column(4, h4("Step 2 · Keep only songs with the same top emotion"), uiOutput("rec2")),
                                                                  column(4, h4("Step 3 · Compute cosine similarity"), helpText("Cosine similarity = Σ(Billboard × K-pop) ÷ (√ΣBillboard² × √ΣK-pop²)"),
                                                                         textOutput("rec3t"))),
                                                                h4("Which language does the similarity of the 5 recommendations come from?"),
                                                                fluidRow(
                                                                  column(7, plotOutput("reclang", height = 250),
                                                                         helpText("Bar length = how similar that song is to the chosen Billboard song (similarity). Red = part contributed by English lyrics, light color = part contributed by Korean lyrics.")),
                                                                  column(5, uiOutput("reclangins")))))),
                           )),
                  
                  # -------------------------------------------------- 부록
                  tabPanel("Appendix", value = "apx",
                           br(),
                           tabsetPanel(id = "apx", type = "pills",
                                       # ---- 장면 ----
                                       tabPanel("Scenes", value = "apx_scene",
                                                sc_ui_apx(), br()),
                                       # ---- 추천 기능 ----
                                       tabPanel("Recommendations", value = "apx_rec",
                                                tabsetPanel(id = "apx_rec_tabs",
                                                            tabPanel("Feature 1 · Find by scene and emotion", value = "ar1", div(class = "v8 v8-a",
                                                                                                                                 div(class = "gorow", HTML("<a class='v8-go' data-go='rec'>← Back to recommendations</a>")),
                                                                                                                                 h3("Feature 1 · Find by scene and emotion"),
                                                                                                                                 p(class = "qline", "The scenes and emotions found in the analysis are used directly as inputs for recommendations. Organized in the order of questions a user might ask."),
                                                                                                                                 div(class = "step", div(class = "sh", span(class = "stag", "Feature 1-1"), h4("How are recommendations picked?")),
                                                                                                                                     div(class = "aflow",
                                                                                                                                         div(tags$b(format(nrow(SC$songs), big.mark = ",")), "K-pop songs with both a scene and emotions"), span(class = "arr", "→"),
                                                                                                                                         div(tags$b("Scene"), HTML("Only songs whose <u>dominant scene</u> is the chosen scene")), span(class = "arr", "→"),
                                                                                                                                         div(tags$b("English share"), "Remove songs outside the slider range"), span(class = "arr", "→"),
                                                                                                                                         div(tags$b("TOP 5"), "Highest share of the chosen emotion (ties: more emotion words first)")),
                                                                                                                                     p(class = "legend", "Emotion shares are the same values as in the emotion analysis (log correction + smoothing). Each song has one dominant scene, so a song is left out of the candidates if the chosen scene is not its dominant scene, even if that scene is mixed in.")),
                                                                                                                                 div(class = "step", div(class = "sh", span(class = "stag", "Feature 1-2"), h4("How many candidates per scene, and how much English is mixed in?")),
                                                                                                                                     div(class = "look", HTML("<b>What to look at</b> The number of candidate songs per scene (bar length) and their mix of English shares (color).")),
                                                                                                                                     plotOutput("a1_pool", height = 420),
                                                                                                                                     div(class = "take", tags$b("What we learn"), HTML(paste0(scn("썸"), " has only 80 candidates. For ", scn("당당함"), " and ", scn("끌림·설렘"), ", 55–57% of candidates have 30%+ English, so narrowing the English share cuts the candidates a lot, while for the ", scn("이별"), "-related scenes 70–79% have under 10% English."))),
                                                                                                                                     p(class = "legend", "Before moving the slider, you can estimate ‘how many songs remain if I look only at Korean songs in this scene’. This matches step ⑤ (English grew within the same scene).")),
                                                                                                                                 div(class = "step", id = "ar1_3", div(class = "sh", span(class = "stag", "Feature 1-3"), h4("Which emotions are good to pick for each scene?")),
                                                                                                                                     div(class = "look", HTML("<b>What to look at</b> For each scene, when each of the 18 emotions is picked one at a time, how many emotions are strong (dark orange) · moderate (light orange) · weak (gray), depending on what % of that emotion the TOP 5 carry on average. Same criteria and colors as the dots next to the emotion chips on the Feature 1 screen.")),
                                                                                                                                     plotOutput("a1_fit", height = 420),
                                                                                                                                     div(class = "take", tags$b("What we learn"), HTML(paste0(scn("당당함"), " and ", scn("끌림·설렘"), " give strong songs for most emotions picked (14–15 strong). ", scn("이별 후 회상"), " and ", scn("헤어짐"), " have only 6 strong, and if you pick emotions like ", emo("신남"), "·", emo("자신감"), ", even the TOP 5 hardly carry that emotion."))),
                                                                                                                                     p(class = "legend", "The ‘characteristic emotions’ in the table below use the same criteria as the scene analysis (average of the two periods 2006–10 and 2021–25, emotion-word basis), and to keep rare emotions from rising to the top, only emotions at 3% or more in that scene are counted. Candidate songs are from all 20 years."),
                                                                                                                                     sc_a1_table()),
                                                                                                                                 div(class = "step", div(class = "sh", span(class = "stag", "Feature 1-4"), h4("Aren't the same songs recommended over and over?")),
                                                                                                                                     div(class = "take", tags$b("What we learn"), sprintf("Across the TOP 5 of all 180 combinations (10 scenes × 18 emotions, %d slots), %d different songs appear, and the most any one song appears is %d times. Recommendations do not pile onto a few songs.", SC_REPEAT$slots, SC_REPEAT$songs, SC_REPEAT$max))),
                                                                                                                                 div(class = "step", div(class = "sh", span(class = "stag", "Feature 1-5"), h4("Limitations")),
                                                                                                                                     tags$ul(class = "lim",
                                                                                                                                             tags$li(HTML("<b>Filtering uses only one dominant scene.</b> A song is left out of the candidates if the chosen scene is not its dominant scene, even if that scene is mixed in.")),
                                                                                                                                             tags$li(HTML("<b>Emotions are measured from lyric words.</b> The mood of the melody and arrangement is not reflected.")),
                                                                                                                                             tags$li(HTML("<b>Some combinations have hardly any strong songs</b> (weak in Feature 1-3). In that case a notice appears on the Feature 1 screen.")),
                                                                                                                                             tags$li(HTML("<b>The YouTube button</b> opens search results for the artist and title. It may not be the official video.")))))),
                                                            tabPanel("Feature 2 · Find by pop song (B. Recommendation methods and validation)", value = "a2",
                                                                     div(div(class = "gorow", HTML("<a class='v8-go' data-go='rec'>← Back to recommendations</a>")),
                                                                         h2("Comparing and validating recommendation methods"),
                                                                         
                                                                         h2("Which method should we recommend with?"),
                                                                         sec("Comparing three recommendation methods (top 5 picked for each of the 1,702 Billboard songs)"),
                                                                         tableOutput("r1tab"),
                                                                         uiOutput("r1ins"),
                                                                         
                                                                         hr(), h2("Are the recommended K-pop songs really similar? Comparing with the most similar pop songs"),
                                                                         sec("How well K-pop can stand in, by emotion"),
                                                                         fluidRow(
                                                                           column(6, h4("Distance to the 5 nearest songs, by top emotion"), plotOutput("r2db", height = 460), helpText("Number on the right = ratio (to Melon ÷ among Billboard). Earnest, the weakest link, is highlighted.")),
                                                                           column(6, uiOutput("r2ins1"))),
                                                                         
                                                                         sec("Which K-pop songs connect to Billboard?"),
                                                                         fluidRow(
                                                                           column(6, h4("Average number of recommendations per Melon song, by release year"), plotOutput("r2yr", height = 260)),
                                                                           column(6, h4("Average number of recommendations by English-share range"), plotOutput("r2eng", height = 180), uiOutput("r2ins2"))),
                                                                         
                                                                         wellPanel(HTML("<b>Conclusion</b> The hybrid method keeps the top emotion while also picking songs with a close emotion mix. But for Hopeful·Earnest·Gleeful songs, which are common in pop, K-pop has few similar songs, so the link is weak and recommendations pile onto the same songs. K-pop songs with more English are recommended more often, so English lyrics act as the link between the two charts.")),
                                                                         br()))
                                                ))
                           )
                  )
      )
    )
  ),
  
  # TAB 3: DATA 2
  nav_panel(
    "Data 2", value = "d2",
    card(
      h2(class = "d2-title", "Passengers drop in the quiet months. Do airlines cut flights, and if not, who fills the seats?"),
      p(class = "d2-subtitle",
        strong("How the tabs build on each other: "),
        "① Some regions have clear quiet months every year → ② some airlines keep flying anyway → ",
        "③ so who sits in their seats in those months? → ④ we check whether something else could explain it → ⑤ what airlines can do."),
      tags$details(
        class = "d1-method-details",
        tags$summary("About the data"),
        tags$ul(
          tags$li(strong("Source: "),
                  tags$a("인천국제공항공사_항공사별 노선별 운송실적 (Public Data Portal, 2026-07-07)",
                         href = "https://www.data.go.kr/data/15062056/fileData.do#/tab-layer-file-05", target = "_blank"),
                  ". We downloaded the monthly CSV files and organized the data from January 2018 to December 2025 into one table ",
                  "(the flight counts in tab 2 also use January–June 2026)."),
          tags$li(strong("Cleaning (prepare_data2_routes.R): "),
                  "kept scheduled international passenger flights only (charter and cargo flights removed), standardized airline names that changed over time, ",
                  "and added arrivals and departures together. Result: data/incheon_routes_monthly.csv, one row = one airline, one destination airport, one month."),
          tags$li(strong("Local passengers: "), "Incheon is where their trip starts or ends (Korean or foreign, paid + free). ",
                  strong("Transfer passengers: "), "Incheon is only a stop on the way: they fly in and change to another flight. They also sit on flights leaving Korea, but they are not local passengers."),
          tags$li(strong("Flights "), "are recorded only from January 2025, so tabs 2 and 3 use 2025. ",
                  "Passenger numbers go back to 2018, so tabs 1 and 4 use several years."),
          tags$li(strong("Years left out: "), "2020–2022 (COVID) and 2023 (recovery year) in tab 1; Japan 2019 too, because of the boycott of Japanese products and travel."),
          tags$li(strong("Per day: "), "tab 1 uses passengers per day, so February is not low just because it is short."),
          tags$li(strong("Airline types: "), "Korean LCC (Jeju Air, Jin Air, T'way, Air Premia, ...), Korean full-service (Korean Air, Asiana), Foreign airlines (all others). Tab 2 explains why we split them this way.")
        )
      )
    ),
    navset_pill(
      id = "d2_tabs",
      
      # ---- Tab 1 ------------------------------------------------
      nav_panel(
        "1. Demand moves with the seasons",
        card(
          d2_question("Which months are busy and which are quiet, and do they come back every year?"),
          
          h5("How much busier or quieter each month is than an average month"),
          plotlyOutput("d2_demand_heat", height = "330px"),
          xp_reading(tags$ul(
            tags$li(HTML("Each cell = passengers per day in that month compared with an average month of the year. ",
                         "<b>Orange = busier</b> (e.g. +17% = 17% more passengers than usual), <b>blue = quieter</b>, white = average. ",
                         "Average of the normal years 2018, 2019, 2024 and 2025.")),
            tags$li(HTML("<b>Passengers here = local passengers</b>: Incheon is where their trip starts or ends (Korean or foreign). Not everyone on a flight leaving Incheon is local: passengers who only change planes here (transfer passengers) are not counted in this tab; they come back in tab 3."))
          )),
          
          h5("Busy and quiet months at a glance"),
          tableOutput("d2_season_table"),
          p(class = "shoe-caption", "Busy = at least 10% more passengers per day than an average month; quiet = at least 10% fewer. Southeast Asia is the other way round: busy in the Korean winter, quiet in May."),
          d2_why(uiOutput("d2_flat_text")),
          
          h5("How big is the season?"),
          plotlyOutput("d2_ratio_plot", height = "300px"),
          xp_reading(tags$ul(
            tags$li(HTML("Passengers per day in the <b>busiest month ÷ the quietest month</b>. 1.43× = the busiest month has 43% more passengers per day than the quietest one; 1.00× = no season.")),
            tags$li(textOutput("d2_ratio_text", inline = TRUE))
          )),
          
          h5("Does the season come back every year?"),
          d2_why(HTML("<b>Why we check this:</b> airlines can only plan for seasons that repeat. ",
                      "If the quiet months come at the same time every year, an airline that keeps its full schedule in those months is making a choice, not being surprised.")),
          plotlyOutput("d2_repeat_plot", height = "300px"),
          xp_reading(tags$ul(
            tags$li(HTML("We compared the 12-month pattern of every pair of normal years (2018, 2019, 2024, 2025). <b>1.0 = exactly the same pattern every year</b>, 0 = no relation between years.")),
            tags$li(textOutput("d2_repeat_text", inline = TRUE))
          )),
          d2_why(uiOutput("d2_focus_text")),
          
          xp_learned(
            strong("The Americas and Europe have the biggest season in our data (busiest month about 1.4× the quietest), and it comes back every year;"),
            " Japan and Northeast Asia have similar demand in every season, with no real busy or quiet month. So the question 'what happens to the planes in the quiet months?' matters most on the Americas routes, and the next tabs focus there."
          )
        )
      ),
      
      # ---- Tab 2 ------------------------------------------------
      nav_panel(
        "2. Do flights follow demand?",
        card(
          d2_question("When passengers go up and down, do airlines add and cut flights?"),
          d2_why(HTML("<b>What we can and cannot see:</b> we count <b>flights</b>, not seats. An airline could also keep its flights and switch to a smaller plane in the quiet months, ",
                      "and that would not show here. So 'does not follow demand' below means 'does not change the number of flights'. ",
                      "We also only see that passengers and flights move together (or not), not which one causes the other.")),
          h5("First: why we split airlines into three types"),
          p("Tab 1 looked at whole regions. But airlines work in different ways, so they may react to the quiet months differently. The clearest difference in our data is how many of their passengers only change planes at Incheon:"),
          plotlyOutput("d2_type_plot", height = "330px"),
          xp_reading(tags$ul(
            tags$li("Share of passengers who change planes at Incheon, 2025 (groups with 2,000+ flights)."),
            tags$li(textOutput("d2_type_text", inline = TRUE)),
            tags$li("So from here on we compare Korean LCCs, Korean full-service airlines and foreign airlines separately. Keep the transfer share in mind: it becomes the key in tab 3.")
          )),
          
          h5("LCCs change flights with demand; full-service flights to the Americas stay flat (2025)"),
          checkboxGroupInput("d2_scatter_groups", NULL, inline = TRUE, choices = D2_SCATTER_GROUPS,
                             selected = c("Korean LCC (all regions)", "Korean full-service, Americas")),
          plotlyOutput("d2_supply_scatter", height = "460px"),
          xp_reading(tags$ul(
            tags$li("One dot = one route in one month of 2025. Right = more passengers than the route's average month; up = more flights."),
            tags$li(strong("Diagonal: "), "flights follow passengers fully (response 1.0). ", strong("Flat line: "),
                    "the same flights every month (response 0). The colored line is fitted to the dots; its slope is the supply response."),
            tags$li(textOutput("d2_scatter_text", inline = TRUE))
          )),
          
          tags$details(
            class = "d1-method-details",
            tags$summary("Is it the airline type or the region? Same region, different airline types"),
            p("LCCs fly mostly short routes in Asia and full-service airlines many long routes, so we compare them inside the same region. ",
              textOutput("d2_region_note", inline = TRUE), " – = fewer than 100 route-months."),
            tableOutput("d2_region_table")
          ),
          
          xp_learned(
            strong("Korean LCCs change their number of flights with the seasons; Korean full-service airlines to the Americas hardly do."),
            " But their local passengers still fall by about 20% in the quiet months (February 2025: −22%, flights only −8%). ",
            "Same flights, fewer passengers: shouldn't each flight carry far fewer passengers in January–March? Tab 3 checks."
          )
        )
      ),
      
      # ---- Tab 3 ------------------------------------------------
      nav_panel(
        "3. Transfer passengers fill the gap",
        card(
          d2_question("Americas routes: same flights, fewer local passengers in the quiet months. Are the planes emptier, and if not, who fills the seats?"),
          d2_why(HTML("<b>Why the Americas and January–March:</b> tab 1 showed that the Americas have the clearest quiet season, and it is always <b>January–March</b> (13–19% fewer local passengers than an average month). ",
                      "So this tab looks at the Americas only and compares the three airline types there.")),
          h5("Every year, January–March on the Americas routes: how big is the drop without and with transfer passengers?"),
          plotlyOutput("d2_total_plot", height = "380px"),
          xp_reading(tags$ul(
            tags$li(HTML("Passengers per day in January–March compared with that year's average month. <b>Coral</b> = local passengers only; <b>teal</b> = local + transfer passengers. ",
                         "No flight counts are needed for this, so we can use every year we have (2018, 2019, 2023, 2024, 2025; Korean LCCs only fly to the Americas from 2023). ",
                         "If transfer passengers fill the gap, the teal bar is much shorter than the coral one.")),
            tags$li(textOutput("d2_total_text", inline = TRUE)),
            tags$li("Korean LCCs first flew to the Americas in October 2022 (Air Premia), so their panel starts in 2023. 2023 was the route's first full year and its passengers were still growing (about 11,000 local passengers in January, 25,000 in July), so part of that year's −41% is growth, not only the season.")
          )),
          
          h5("Why only the Americas? The same comparison for every region (average of 2018, 2019, 2023, 2024, 2025)"),
          plotlyOutput("d2_buffer_compare", height = "520px"),
          xp_reading(tags$ul(
            tags$li("For each region and airline type: how much smaller the month-to-month swing in passengers per day becomes when transfer passengers are added (5-year average, no flight counts needed). 40% = transfers remove 40% of the swing; 0% = no help. Groups with fewer than 3 years or 300,000 passengers a year are left out."),
            tags$li(textOutput("d2_compare_text", inline = TRUE))
          )),
          
          xp_learned(
            tags$div(style = "font-size: 1.2rem; font-weight: 800; margin-bottom: 6px;",
                     "Korean full-service airlines to the Americas can keep the same flights all year because of the transfer buffer."),
            "In the quiet months they lose local passengers, but transfer passengers rise at the same time. In every year from 2018 to 2025, adding transfer passengers made the January–March drop much smaller (on average −16% → −7%). Outside the Americas this buffer is small. ",
            "Korean LCCs flying long-haul (mostly Air Premia) have few transfer passengers and no such buffer."
          )
        )
      ),
      
      # ---- Tab 4 ------------------------------------------------
      nav_panel(
        "4. Can we trust it?",
        card(
          d2_question("Could something else explain the results?"),
          
          h5("Check (tab 2): the supply response computed three ways (2025)"),
          plotlyOutput("d2_checks_plot", height = "380px"),
          xp_reading(tags$ul(
            tags$li("One line per group; each dot is the supply response computed in a different way. Lines that keep their order = the result does not depend on the method."),
            tags$li(strong("Without holidays: "), "Lunar New Year (Jan/Feb) and Chuseok 2025 (Oct) left out. ",
                    strong("All routes added up: "), "months in which a route paused (0 flights) also count."),
            tags$li(textOutput("d2_checks_text", inline = TRUE))
          )),
          
          h5("What we could not fix"),
          tags$ul(
            tags$li("We count flights, not seats: airlines could adjust with smaller planes, which we cannot see."),
            tags$li("Flights are recorded only from January 2025, so the supply results in tab 2 rest on one year (2025)."),
            tags$li(textOutput("d2_limit_lcc", inline = TRUE)),
            tags$li("We do not know where transfer passengers come from, so we cannot say why their demand peaks in the quiet months."),
            tags$li("The data has no nationality, so we only speak of local passengers (start or end their trip at Incheon), not of who they are."),
            tags$li("These are patterns, not proof of cause: transfer demand may also have its own seasons.")
          )
        )
      ),
      
      # ---- Tab 5 ------------------------------------------------
      nav_panel(
        "5. Key insights",
        card(
          class = "d2-tab-insight",
          d2_question("So what? What should airlines do with this?"),
          p(class = "d2-insight-headline", textOutput("d2_insight_headline", inline = TRUE)),
          uiOutput("d2_insight_boxes"),
          h5("How we got here"),
          tags$ol(
            tags$li("Tab 1: the Americas have a big season that comes back every year, so airlines know their quiet months."),
            tags$li("Tab 2: Korean LCCs cut flights in the quiet months; Korean full-service airlines to the Americas keep almost the same schedule."),
            tags$li("Tab 3: they can do this because of the transfer buffer: in every year from 2018 to 2025, when local passengers fall in January–March, transfer passengers make the drop much smaller."),
            tags$li("Tab 4: the flight result holds when measured three ways.")
          ),
          h5("What airlines can do"),
          uiOutput("d2_insight_actions")
        )
      )
    )
  ),
  
  # TAB 4: AI
  nav_panel(
    "AI", value = "ai",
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
  
  # K slider: recalculate only when the slider has stopped for 0.3 s, not for every K passed while dragging
  K_val <- debounce(reactive(input$K), 300)
  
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
    find_similar_shoes(q$vector, K_val(), exclude_id = q$id)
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
                p(sprintf("ID %d at K = %d", res$best_id, K_val())),
                theme = value_box_theme(bg = "#FFFFFF", fg = "#4A3222"))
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
    plot_shoe(reconstruct_shoe(query_data()$vector, K_val()))
  })
  
  output$recon_caption <- renderText({
    k <- K_val()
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
  
  upload_search <- reactive(find_similar_shoes(upload_vector(), K_val()))   # no shoe to leave out
  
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
                  p(sprintf("ID %d at K = %d", res$best_id, K_val())),
                  theme = value_box_theme(bg = "#FFFFFF", fg = "#4A3222"))
      ),
      p(strong("Votes: "),
        HTML(paste(sprintf("%s %d", cat_badge(names(counts)), as.integer(counts)), collapse = " &nbsp; ")))
    )
  })
  
  output$upload_processed <- renderPlot(plot_shoe(upload_vector()))
  
  output$upload_recon <- renderPlot(plot_shoe(reconstruct_shoe(upload_vector(), K_val())))
  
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
    tolower(easiest), 100 * loo_result$by_cat[K_val(), easiest], K_val()))
  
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
                       cat_name, 100 * loo_result$by_cat[K_val(), cat_name], K_val())
      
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
    D <- as.matrix(dist(pca_data$scores[, seq_len(K_val()), drop = FALSE]))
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
    k <- K_val()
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
    k <- K_val()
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
    k <- K_val()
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
               list(type = "line", x0 = K_val(), x1 = K_val(), y0 = 0, y1 = 100,
                    line = list(color = "#E76F51", dash = "dot")),
               list(type = "line", x0 = LOO_BEST_K, x1 = LOO_BEST_K, y0 = 0, y1 = 100,
                    line = list(color = "grey40", dash = "dash"))),
             annotations = list(
               list(x = K_val(), y = 100, text = sprintf("Selected K = %d", K_val()),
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
    ks <- sort(unique(c(1L, 5L, LOO_BEST_K, min(50L, K_MAX), K_val())))
    ks <- ks[ks <= K_MAX]
    old <- par(mfrow = c(1, length(ks) + 1), mar = c(1, 1, 3, 1))   # +1 for the original photo
    on.exit(par(old))
    
    plot_shoe(query_data()$vector, paste0("Original\n(ID ", query_data()$id, ")"),
              bottom = "all 4,096 pixels")
    for (k in ks) {
      lab <- c(if (k == LOO_BEST_K) "best K", if (k == K_val()) "selected")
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
  
  # DATA 1 TAB (from pre_final_final) ------------------------------
  # 주소 끝에 ?tab=rec 처럼 붙이면 그 화면이 바로 열립니다 (d1, t1, t2, t3, rec, apx, a2)
  observe({ q <- parseQueryString(session$clientData$url_search); tb <- q$tab; if (is.null(tb)) return()
  if (tb %in% c("pca", "d1", "d2", "ai")) { updateNavbarPage(session, "nav", selected = tb); return() }
  updateNavbarPage(session, "nav", selected = "d1")
  if (tb %in% c("t1", "t2", "t3", "rec", "apx")) updateTabsetPanel(session, "d1tabs", selected = tb)
  if (tb == "a2") { updateTabsetPanel(session, "d1tabs", selected = "apx"); updateTabsetPanel(session, "apx", selected = "apx_rec"); updateTabsetPanel(session, "apx_rec_tabs", selected = "a2") } })
  
  SB <- res$songs$B; SM <- res$songs$M
  QB <- as.matrix(SB[, E]); CM <- as.matrix(SM[, E])
  choices <- setNames(seq_len(nrow(SB)), sprintf("%s – %s (%d)", SB$title, SB$artist, SB$year))
  ex <- sapply(list(c("Someone Like You", "Adele"), c("Happy", "Pharrell"), c("Uptown Funk", "Mark Ronson"), c("Shape of You", "Ed Sheeran")),
               function(x) which(SB$title == x[1] & startsWith(SB$artist, x[2]))[1])
  updateSelectizeInput(session, "bsong", choices = choices, selected = ex[1], server = TRUE)
  for (i in 1:4) local({ k <- i; observeEvent(input[[paste0("ex", k)]], updateSelectizeInput(session, "bsong", choices = choices, selected = ex[k], server = TRUE)) })
  
  # 가수 첫 글자로 찾기: 글자 → 가수 → 노래
  AB <- SB$artist; ini <- toupper(substr(AB, 1, 1)); grp <- ifelse(ini %in% LETTERS, ini, "기타")
  observeEvent(input$letter, {
    a <- unique(AB[grp == input$letter]); a <- a[order(tolower(a))]; n <- table(AB)[a]
    updateSelectizeInput(session, "artist", choices = setNames(a, sprintf("%s (%d songs)", a, n)), selected = character(0)) })
  output$songlist <- renderUI({ req(input$letter)
    if (!any(grp == input$letter)) return(helpText("No artists start with this letter."))
    req(input$artist); rows <- which(AB == input$artist); rows <- rows[order(SB$year[rows], SB$title[rows])]
    radioButtons("asong", sprintf("Songs by %s (%d)", input$artist, length(rows)),
                 choices = setNames(rows, sprintf("%s (%d)", SB$title[rows], SB$year[rows])), selected = character(0)) })
  observeEvent(input$asong, updateSelectizeInput(session, "bsong", choices = choices, selected = input$asong, server = TRUE))
  # 기능 2 사이드바: 지금 고른 곡
  output$bpicked <- renderText({ i <- as.integer(input$bsong); if (!length(i) || is.na(i)) return("None yet")
  sprintf("%s – %s (%d)", SB$title[i], SB$artist[i], SB$year[i]) })
  
  # ================================================ Billboard Song
  rec <- reactive({
    i <- as.integer(input$bsong); req(!is.na(i))
    p <- QB[i, ]; t <- which.max(p)
    sim <- as.vector(CM %*% p) / (sqrt(rowSums(CM^2)) * sqrt(sum(p^2)))
    top <- max.col(CM, "first"); cand <- which(top == t)
    picks <- cand[order(-sim[cand])][1:min(5, length(cand))]; fb <- rep(FALSE, length(picks))
    if (length(picks) < 5) { other <- setdiff(order(-sim), cand)[1:(5 - length(picks))]; picks <- c(picks, other); fb <- c(fb, rep(TRUE, length(other))) }
    list(i = i, p = p, t = t, sim = sim, cand = cand, picks = picks, fb = fb)
  })
  output$sel <- renderUI({ r <- rec(); o <- order(-r$p)
  wellPanel(h3(sprintf("%s – %s (%d)", SB$title[r$i], SB$artist[r$i], SB$year[r$i])),
            p(sprintf("Top emotion %s %s · 2nd %s %s · 3rd %s %s", E[o[1]], pc(r$p[o[1]], 0), E[o[2]], pc(r$p[o[2]], 0), E[o[3]], pc(r$p[o[3]], 0)))) })
  output$rec1 <- renderPlot({ r <- rec(); o <- order(-r$p)[1:6]
  d <- data.frame(e = factor(E[o], rev(E[o])), v = r$p[o])
  ggplot(d, aes(v, e)) + geom_col(fill = COL[["B"]], width = .6) + geom_text(aes(label = pc(v)), hjust = -0.1, family = KFONT, size = 4) +
    scale_x_continuous(labels = function(x) paste0(x * 100, "%"), expand = expansion(c(0, .3))) + labs(x = NULL, y = NULL) + theme_app(13) })
  output$rec2 <- renderUI({ r <- rec(); n <- length(r$cand)
  tagList(h3(sprintf("%d / %d songs", n, nrow(SM))), p(sprintf("Melon K-pop songs whose top emotion is %s (%s)", E[r$t], pc(n / nrow(SM)))),
          if (n < 5) p(sprintf("There are only %d candidates, so the remaining slots are filled with the most similar songs that have a different top emotion.", n))) })
  output$rec3 <- renderPlot({ r <- rec()
  d <- data.frame(s = r$sim[r$cand], y = runif(length(r$cand))); pk <- data.frame(s = r$sim[r$picks[!r$fb]], y = seq(.15, .85, length.out = sum(!r$fb)))
  ggplot(d, aes(s, y)) + geom_point(colour = COL[["ghost"]], size = 1.6) + geom_point(data = pk, colour = COL[["M"]], size = 3.4) +
    scale_x_continuous(limits = c(min(.4, min(d$s)), 1), labels = function(x) paste0(x * 100, "%")) + labs(x = "Cosine similarity", y = NULL) +
    theme_app(12) + theme(axis.text.y = element_blank(), panel.grid.major.y = element_blank()) })
  # 추천 곡의 유사도를 영어/한국어 가사 몫으로 나누기 (5단계)
  ENM <- res$songs$enM; KOM <- res$songs$koM
  reclang <- reactive({ r <- rec(); p <- r$p; j <- r$picks
  wEn <- as.vector(ENM[j, , drop = FALSE] %*% p); wKo <- as.vector(KOM[j, , drop = FALSE] %*% p)
  share <- ifelse(wEn + wKo > 0, wEn / (wEn + wKo), 0)
  top <- t(sapply(seq_along(j), function(k) { ct <- p * (ENM[j[k], ] + KOM[j[k], ]); o <- order(-ct)[1:2]
  c(E[o[1]], if (ENM[j[k], o[1]] >= KOM[j[k], o[1]]) "English" else "Korean",
    E[o[2]], if (ENM[j[k], o[2]] >= KOM[j[k], o[2]]) "English" else "Korean") }))
  list(j = j, sim = r$sim[j], share = share, top = top) })
  output$reclang <- renderPlot({ L2 <- reclang(); r <- rec()
  lab <- sprintf("%d. %s", seq_along(L2$j), SM$title[L2$j])
  d <- rbind(data.frame(s = lab, v = L2$sim * L2$share, g = "Part from English lyrics"),
             data.frame(s = lab, v = L2$sim * (1 - L2$share), g = "Part from Korean lyrics"))
  d$s <- factor(d$s, rev(lab)); d$g <- factor(d$g, c("Part from English lyrics", "Part from Korean lyrics"))
  ggplot(d, aes(v, s, fill = g)) + geom_col(width = .62) +
    scale_fill_manual(values = c("Part from English lyrics" = COL[["M"]], "Part from Korean lyrics" = "#f0b4b0")) +
    scale_x_continuous(labels = function(x) paste0(round(x * 100), "%")) + labs(x = "Similarity", y = NULL) + theme_app(12) })
  output$reclangins <- renderUI({ L2 <- reclang(); hi <- which.max(L2$share); lo <- which.min(L2$share)
  f <- function(k) sprintf("%s (%s)", L2$top[k, 1], L2$top[k, 2])
  ins(c(sprintf("On average, English lyrics contribute <b>%s</b> of the similarity of the 5 recommendations. Compare it with the K-pop average (%s).", pc(mean(L2$share), 0), pc(EM0$total, 0)),
        sprintf("The recommendation leaning most on English is <b>%s</b> (%s), and the one leaning most on Korean is <b>%s</b> (English %s).", SM$title[L2$j[hi]], pc(L2$share[hi], 0), SM$title[L2$j[lo]], pc(L2$share[lo], 0)),
        sprintf("For the #1 song ‘%s’, the emotion contributing most to the similarity is %s, followed by %s. The language in parentheses mainly produced that emotion, showing how the <b>division of emotions between languages</b> seen in step ③ worked in this song.", SM$title[L2$j[1]], f(1), sprintf("%s (%s)", L2$top[1, 3], L2$top[1, 4])))) })
  output$rec3t <- renderText({ r <- rec(); s <- r$sim[r$cand]; sprintf("Of %d candidates: max %s, median %s. Red dots are the Top 5.", length(s), pc(max(s)), pc(median(s))) })
  output$rect <- renderText({ r <- rec(); sprintf("Step 4 · Recommended K-pop Top 5 (out of %d %s candidates)", length(r$cand), E[r$t]) })
  # 추천 K-pop 5곡: 카드 (멜론 모바일 차트처럼 한 곡씩). 설명 문장은 원래 표(rectab)와 같습니다.
  output$rec_cards <- renderUI({ r <- rec(); p <- r$p; op <- order(-p)
  div(class = "mlist", lapply(seq_along(r$picks), function(k) {
    j <- r$picks[k]; q <- CM[j, ]; oq <- order(-q); dj <- which.max(abs(q - p)); d <- q[dj] - p[dj]
    why <- if (!r$fb[k]) paste0(sprintf("Same top emotion, %s (Billboard %s · this song %s). ", E[op[1]], pc(p[op[1]], 0), pc(q[op[1]], 0)),
                                if (op[2] == oq[2]) sprintf("Same 2nd emotion too, %s. ", E[op[2]]) else sprintf("2nd emotion: Billboard %s, this song %s. ", E[op[2]], E[oq[2]]))
    else sprintf("Added a song with a different top emotion (%s) due to too few candidates. ", E[oq[1]])
    rec_card(k, SM$title[j], SM$artist[j], tile = sc_short(E[oq[1]]), tile_emo = E[oq[1]],
             chips = c(as.integer(SM$year[j]), sprintf("Korean lyrics %.0f%%", 100 - SM$eng_pct[j]), sprintf("Similarity <b>%s</b>", pc(r$sim[j]))),
             why = paste0(why, sprintf("Biggest difference: %s (this song has %.0f%%p %s)", E[dj], abs(d) * 100, if (d > 0) "more" else "less")),
             note = if (r$fb[k]) "This slot was filled with a song with a different top emotion because there were fewer than 5 candidates." else NULL)
  })) })
  
  
  # ================================================ 1 영어 가사가 늘었다
  EM0 <- res$engemo
  # ================================================ 2-3 누가 움직였나
  output$movplot <- renderPlot({ d <- res$moved$tab
  dl <- rbind(data.frame(year = d$year, v = d$K, g = "K-pop → Billboard 20-yr average"), data.frame(year = d$year, v = d$B, g = "Billboard → K-pop 20-yr average"))
  ggplot(dl, aes(year, v, colour = g)) + geom_line(linewidth = .9) + geom_point() +
    geom_smooth(method = "lm", se = FALSE, linetype = "dashed", formula = y ~ x) +
    scale_colour_manual(values = c(COL[["M"]], COL[["B"]])) + expand_limits(y = 0) +
    labs(x = NULL, y = "Distance (1 − cosine similarity)") + theme_app() + guides(colour = guide_legend(nrow = 2)) })
  output$movins <- renderUI({ mv <- res$moved
  ins(c(sprintf("K-pop moved toward Billboard's 20-year average at <b>%s</b> per decade (%s). This is a significant change.", num(mv$K["slope"]), pval(mv$K["p"])),
        sprintf("In contrast, Billboard moved toward K-pop's 20-year average at <b>%s</b> per decade, %s, so there was no change.", num(mv$B["slope"]), pval(mv$B["p"])),
        "<b>So the side that moved was K-pop.</b> Billboard stayed put and K-pop approached it. The direction ‘Korean songs became more pop-like’ is confirmed by the data.")) })
  
  # ②-1: "이 문장이 어떻게 나왔는지" 펼쳐 보기
  output$engwhy <- renderUI({ EV <- res$conf$valid$eng; B <- res$engbuck; nm <- names(B)[-(1:2)]
  td <- "padding:3px 10px;border-top:1px solid #ddd"
  tags$details(style = "margin:10px 0 14px",
               tags$summary(tags$b("How statement 2 was derived (click to expand)")),
               div(style = "padding:10px 4px",
                   p(tags$b("① Pair two numbers for each song."), sprintf(" For each of the %s Melon songs, we take ‘that song's English share’ and ‘that song's share of the emotion’ as a pair. The question is ‘do songs with a larger left value also tend to have a larger right value?’", format(res$n[["M"]], big.mark = ","))),
                   p(tags$b("② The simplest check is to group and average.")),
                   tags$table(style = "border-collapse:collapse;font-size:13px;margin:6px 0 10px",
                              tags$tr(tags$th("English share range", style = "padding:3px 10px;text-align:left"),
                                      lapply(c("Songs", nm), function(h) tags$th(h, style = "padding:3px 10px;text-align:right"))),
                              lapply(seq_len(nrow(B)), function(k)
                                tags$tr(tags$td(B$bucket[k], style = td),
                                        tags$td(B$n[k], style = paste0(td, ";text-align:right")),
                                        lapply(nm, function(e) tags$td(pc(B[[e]][k]), style = paste0(td, ";text-align:right")))))),
                   p("Gleeful and Confident rise steadily as English increases, and Sad falls. Calm goes up and down, so there is no relationship."),
                   p(tags$b("③ A correlation coefficient sums this up in one number."), " Where to cut the ranges is arbitrary, so we look at all songs at once without ranges. Close to +1 means more English goes with more of that emotion, 0 means no relationship, and −1 means the opposite."),
                   p(tags$b("④ Spearman correlation uses ranks."), " We line songs up by English share and by emotion share and see whether the two rankings are similar. Because it uses ranks instead of values, a small number of 100%-English songs cannot drive the result."),
                   p(tags$b("⑤ Result"), HTML(sprintf(": <b>%d</b> of the 18 were significant. The strongest are %s; the two that were not significant are %s, with correlations almost at 0.",
                                                      EV$nsig, paste(sprintf("%s (%+.2f)", EV$top$emotion, EV$top$rho), collapse = ", "), paste(EV$nsig_emo, collapse = " and ")))),
                   p(tags$b("⑥ What ‘significant’ means"), ": the probability (p-value) of seeing a correlation this large, assuming no relationship at all, is below 0.05. It does not mean ‘the probability this correlation is due to chance’; it means ‘if it were chance, this would be unlikely’."),
                   p(style = "color:#8a5a12", tags$b("Caution"), ": this is correlation, not causation. Whether ‘songs became gleeful because they used English’ or ‘gleeful songs used English’ cannot be told here, so in ③ we check by comparing the two languages within the same song."))) })
  
  # ================================================ 2-4 반사실: 영어 비중 고정
  CF <- res$cf; CFa <- CF$actual[1] - CF$actual[nrow(CF)]; CFf <- CF$actual[1] - CF$frozen[nrow(CF)]
  output$cfplot <- renderPlot({
    d <- rbind(data.frame(p = CF$period, v = CF$actual, g = "Actual"),
               data.frame(p = CF$period, v = CF$frozen, g = sprintf("If the English share were fixed at %s", pc(res$cf_s0, 0))))
    d$g <- factor(d$g, unique(d$g))
    ggplot(d, aes(p, v, fill = g)) + geom_col(position = position_dodge(width = .72), width = .62) +
      geom_text(aes(label = num(v)), position = position_dodge(width = .72), vjust = -0.6, family = KFONT, size = 3.7) +
      scale_fill_manual(values = c("Actual" = COL[["M"]], setNames(COL[["ghost"]], levels(d$g)[2]))) +
      expand_limits(y = max(d$v) * 1.15) + labs(x = NULL, y = "Distance to Billboard") + theme_app() + guides(fill = guide_legend(nrow = 2)) })
  output$cftab <- renderTable({ d <- CF
  data.frame(Period = d$period, `English share` = pc(d$eng_share, 0), `Actual distance` = num(d$actual),
             `English share fixed at 10%` = num(d$frozen), Difference = num(d$frozen - d$actual), check.names = FALSE) })
  output$cfins <- renderUI({ z <- nrow(CF)
  ins(c(sprintf("In reality, the distance went from <b>%s → %s</b>, narrowing by %s.", num(CF$actual[1]), num(CF$actual[z]), num(CFa)),
        sprintf("If the English share had not grown from %s, it would have gone <b>%s → %s</b>, narrowing by only %s.", pc(res$cf_s0, 0), num(CF$actual[1]), num(CF$frozen[z]), num(CFf)),
        sprintf("<b>About %.0f%% of the narrowed distance came from the growing English share.</b> In all four periods the fixed case is farther away, so the direction never flips.", 100 * (CFa - CFf) / CFa),
        sprintf("However, each period has only about %d songs, so the distance is bumpy (2016–20 is especially high). Focus on the direction being the same across the four periods rather than on the size.", round(res$n[["M"]] / 4)))) })
  
  # ================================================ 2-6 매개 효과 분해 (지금 화면에서는 쓰지 않음)
  MD <- res$med; MDs <- MD[MD$q_total < .05, ]
  output$medplot <- renderPlot({ d <- MDs; d$e <- factor(d$emotion, d$emotion[order(-d$total)])
  d$kind <- ifelse(d$lo > 0 | d$hi < 0, "English pathway", "No English pathway")
  ggplot(d, aes(y = e)) + geom_vline(xintercept = 0, colour = COL[["mute"]]) +
    geom_segment(aes(x = total, xend = direct, yend = e, colour = kind), linewidth = 1.3, alpha = .55) +
    geom_point(aes(x = total), shape = 21, fill = "white", colour = COL[["mute"]], size = 3.2, stroke = 1.1) +
    geom_point(aes(x = direct, colour = kind), size = 3.4) +
    geom_text(aes(x = .064, label = sprintf("indirect %s%%p", pp(indirect))), hjust = 1, family = KFONT, size = 3.8) +
    scale_colour_manual(values = c("English pathway" = COL[["M"]], "No English pathway" = COL[["ghost"]])) +
    scale_x_continuous(labels = function(x) round(x * 100), limits = c(-.05, .064)) +
    labs(x = "Change per decade (%p) · hollow dot = total effect, colored dot = direct effect", y = NULL) + theme_app() })
  output$medtab <- renderTable({ d <- MDs[order(-abs(MDs$total)), ]
  data.frame(Emotion = d$emotion, `Total effect (year only)` = pp(d$total), `Direct effect (with English)` = pp(d$direct),
             `Indirect effect (via English)` = pp(d$indirect), `Indirect effect 95% interval` = sprintf("%s ~ %s", pp(d$lo), pp(d$hi)),
             `Mediated share` = ifelse(is.na(d$ratio) | d$ratio < -1 | d$ratio > 2, "–", sprintf("%.0f%%", 100 * d$ratio)),
             Verdict = ifelse(d$lo > 0 | d$hi < 0, ifelse(!is.na(d$ratio) & d$ratio > .8, "Almost all via English", "Partly via English"), "Unrelated to English"),
             check.names = FALSE) })
  output$medins <- renderUI({ d <- MDs; none <- d$emotion[d$lo <= 0 & d$hi >= 0]; r <- function(e) d[d$emotion == e, ]
  ins(c(sprintf("<b>The rises in Gleeful (%s%%p/decade) and Confident (%s%%p/decade) become almost 0 (%s%%p and %s%%p) once the English share is taken into account.</b> The mediated share is around 100%%, so the rise of both emotions came almost entirely from growing English lyrics.",
                pp(r("Gleeful")$total), pp(r("Confident")$total), pp(r("Gleeful")$direct), pp(r("Confident")$direct)),
        sprintf("Much of the change in Mournful (%d%%), Excited (%d%%) and Sad (%d%%) also went through the English pathway. In contrast, %s stayed the same even with English considered, so it reflects change in the Korean lyrics themselves.",
                round(100 * r("Mournful")$ratio), round(100 * r("Excited")$ratio), round(100 * r("Sad")$ratio), paste(none, collapse = ", ")),
        "<b>In short, convergence happened, and its channel was English lyrics.</b> The right way to put it is not ‘it wasn't convergence’ but ‘it converged through English’.")) })
  
  # ================================================ 3-3 언어가 감정을 나눠 맡는다
  output$divplot <- renderPlot({
    P <- EM0$prof
    if (isTRUE(input$dropRom)) { P <- P[, colnames(P) != "Romantic", drop = FALSE]; P <- P / rowSums(P) }
    pick <- E[E %in% input$emoPick]; pick <- pick[pick %in% colnames(P)]
    rest <- setdiff(colnames(P), pick); req(length(pick) > 0)
    rows <- c("Billboard" = "bb", "K-pop English part" = "en", "K-pop Korean part" = "ko")
    d <- do.call(rbind, lapply(names(rows), function(nm) { v <- P[rows[[nm]], ]
    data.frame(who = nm, e = c(pick, if (length(rest)) "Other"),
               v = c(as.numeric(v[pick]), if (length(rest)) sum(v[rest]))) }))
    lv <- c(pick, if (length(rest)) "Other")
    d$who <- factor(d$who, rev(names(rows))); d$e <- factor(d$e, rev(lv))
    cols <- c(EPAL[pick], "Other" = "#DDDAD2")
    ggplot(d, aes(v, who, fill = e)) + geom_col(width = .6, colour = "white", linewidth = .4) +
      geom_text(aes(label = ifelse(v >= .09, paste0(e, "\n", pc(v, 1)), ifelse(v >= .055, pc(v, 1), ""))), position = position_stack(vjust = .5),
                family = KFONT, fontface = "bold", size = 3.8, lineheight = .95,
                colour = ifelse(d$e == "Other", "#55534D", "white")) +
      scale_fill_manual(values = cols, breaks = lv) +
      scale_x_continuous(labels = function(x) paste0(x * 100, "%"), expand = c(0, 0)) +
      labs(x = NULL, y = NULL, fill = NULL) + theme_app(14) +
      theme(legend.position = "bottom", axis.text.y = element_text(face = "bold", size = 14, colour = "#17181c"),
            axis.text.x = element_text(size = 12, colour = "#3b3f47"), legend.text = element_text(size = 13, face = "bold", colour = "#17181c")) +
      guides(fill = guide_legend(nrow = 2, keywidth = unit(11, "pt"), keyheight = unit(11, "pt"))) })
  output$divins <- renderUI({ P <- EM0$prof; g <- function(r, e) pc(P[r, e]); tot <- EM0$total
  ins(c(sprintf("<b>The two languages have different emotion mixes.</b> The English part has Gleeful %s · Confident %s, while the Korean part has only %s · %s. Conversely, Glad is Korean %s · English %s, and Brooding is %s · %s, flipped.",
                g("en", "Gleeful"), g("en", "Confident"), g("ko", "Gleeful"), g("ko", "Confident"),
                g("ko", "Glad"), g("en", "Glad"), g("ko", "Brooding"), g("en", "Brooding")),
        sprintf("<b>What matters is that ‘English and Korean lyrics express different emotion mixes’.</b> Because the two parts differ, when the mixing ratio (English %s) changes, the song's overall emotion mix moves.", pc(tot)))) })
  
  # ③-2 아래: 영어 비중이 늘면서 어떤 감정이 움직였나
  output$cfemotab <- renderTable({ d <- res$cfemo[order(-res$cfemo$closed), ]
  d <- d[abs(d$closed) >= 0.002, ]
  data.frame(Emotion = d$emotion, Billboard = pc(d$bb), `If English share were fixed` = pc(d$frozen), Actual = pc(d$actual),
             `Gap with Billboard` = sprintf("%.1f%%p → %.1f%%p", abs(d$frozen - d$bb) * 100, abs(d$actual - d$bb) * 100),
             Verdict = ifelse(d$closed > 0, "Closer", "Farther"), check.names = FALSE) })
  output$cfemoins <- renderUI({ d <- res$cfemo; up <- sum(d$closed > 0.002); dn <- sum(d$closed < -0.002)
  lack <- d$emotion[d$frozen < d$bb & d$closed > 0.002]; over <- d$emotion[d$frozen > d$bb & d$closed > 0.002]
  ins(c(sprintf("If only the English share of K-pop in 2021–25 is set back to %s, the gap widens in <b>%d</b> of the %d emotions whose gap changes by 0.2%%p or more. In other words, in reality those %d emotions moved toward Billboard.",
                pc(res$cf_s0, 0), up, up + dn, up),
        sprintf("<b>Filling emotions that were scarce</b>: %s. English lyrics added emotions that were rare in Korean lyrics.", paste(head(lack, 4), collapse = ", ")),
        sprintf("<b>Thinning emotions that were excessive</b>: %s. As English lyrics were mixed in, emotions common on the Korean side were diluted.", paste(head(over, 4), collapse = ", ")),
        "<b>It moved broadly in both directions, not in just one or two emotions.</b> The result comes not from ‘English resembling Billboard’ but from ‘English differing from Korean’.")) })
  
  # ================================================ 3-5 강건성
  output$robplot <- renderPlot({ RB <- res$robust
  d <- rbind(data.frame(year = res$years, v = RB$base$tab$d, g = "Original 18 emotions"),
             data.frame(year = res$years, v = RB$nolove$tab$d, g = "Excluding love/사랑"),
             data.frame(year = res$years, v = RB$norom$tab$d, g = "Excluding the Romantic emotion"))
  d$g <- factor(d$g, unique(d$g))
  ggplot(d, aes(year, v, colour = g)) + geom_line(linewidth = .9) +
    geom_smooth(method = "lm", se = FALSE, linetype = "dashed", linewidth = .7, formula = y ~ x) +
    scale_colour_manual(values = c(COL[["ghost"]], COL[["M"]], COL[["B"]])) + expand_limits(y = 0) +
    labs(x = NULL, y = "Distance between the two charts' averages") + theme_app() + guides(colour = guide_legend(nrow = 2)) })
  output$robtab <- renderTable({ RB <- res$robust; ks <- c(base = "Original 18 emotions", nolove = "Excluding love/사랑", norom = "Excluding the Romantic emotion")
  do.call(rbind, lapply(names(ks), function(k) { x <- RB[[k]]
  data.frame(Calculation = ks[[k]], `Distance change per decade` = num(x$tr["slope"]), `p-value` = pval(x$tr["p"]),
             `English-part distance` = num(x$en), `Korean-part distance` = num(x$ko), check.names = FALSE) })) })
  output$robins <- renderUI({ RB <- res$robust
  ins(c(sprintf("K-pop's English emotion words are heavily concentrated in the love family (sum of log values %d). So one may suspect the convergence is an illusion created by the single word ‘love’.", round(RB$n_love["M"])),
        sprintf("But when love and 사랑 are removed from both charts, the declining distance trend actually gets stronger (per decade %s → %s, %s).", num(RB$base$tr["slope"]), num(RB$nolove$tr["slope"]), pval(RB$nolove$tr["p"])),
        sprintf("The same holds when the whole Romantic emotion is removed (per decade %s, %s), and in both cases the English part is close to Billboard while the Korean part is far. <b>The conclusion is not due to ‘love’.</b>", num(RB$norom$tr["slope"]), pval(RB$norom$tr["p"])))) })
  
  # ================================================ 4 종합
  output$sumtab <- renderTable({ mv <- res$moved; z <- res$partdist[nrow(res$partdist), ]
  data.frame(Step = c("Tab 1 · English lyrics grew", "Steps ①② · Did emotions grow closer?", "Step ③ · Difference between the two languages"),
             Question = c("How much has English grown in Korean songs?", "Did K-pop's emotions move toward Billboard?", "Do English and Korean carry the same emotions?"),
             `What we learned` = c(sprintf("English share of lyrics %.0f%% → %.0f%%, English share of emotion words %s → %s", V$eng$ym[1], V$eng$ym[20], pc(EM0$yr[1], 0), pc(EM0$yr[20], 0)),
                                   sprintf("Distance between the charts fell by %s per decade (%s). K-pop moved (%s), Billboard stayed put (%s). About %.0f%% of the narrowed distance is due to the growing English share", num(cv$full["slope"]), pval(cv$full["p"]), pval(mv$K["p"]), pval(mv$B["p"]), 100 * (CFa - CFf) / CFa),
                                   "English and Korean lyrics differ in emotion mix (Gleeful 7.5% vs 1.2%). As the mixing ratio changed, the gap narrowed in 10 emotions"),
             `Analyses behind it` = c("1. Direction & Topic", "Step ①-2 Who moved closer · ②-2 Counterfactual", "Step ③-2 Comparing the two languages · ③-4 Robustness"), check.names = FALSE) })
  output$p1eng <- renderPlot({
    d <- rbind(data.frame(year = res$years, v = V$eng$ym, g = "English share of all lyrics"),
               data.frame(year = res$years, v = EM0$yr * 100, g = "English share of emotion words"))
    d$g <- factor(d$g, unique(d$g))
    ggplot(d, aes(year, v, colour = g)) + geom_line(linewidth = 1) + geom_point() +
      geom_smooth(method = "lm", se = FALSE, linetype = "dashed", linewidth = .7, formula = y ~ x) +
      scale_colour_manual(values = c(COL[["M"]], COL[["B"]])) +
      scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, NA)) +
      labs(x = NULL, y = NULL) + theme_app() + guides(colour = guide_legend(nrow = 2)) })
  output$p1data <- renderTable(data.frame(
    Source = c("Melon year-end chart", "Billboard Year-End Hot 100"),
    `Total songs` = c(OV$melon, OV$billboard),
    `Foreign pop removed` = c(OV$melon_pop, 0),
    `Songs without emotion words removed` = c(OV$zero_M, OV$zero_B),
    `Songs analyzed` = c(res$n[["M"]], res$n[["B"]]),
    `Emotion-word forms found in lyrics` = c(sprintf("Korean %d", OV$ko_forms), sprintf("English %d", OV$en_forms)), check.names = FALSE))
  output$p1dict <- renderTable({ d <- res$dict
  data.frame(Type = rep(c("Positive", "Negative"), c(10, 8)), Emotion = d$emotion, `English tag` = d$eng_name, `# Korean words` = d$ko_n, `Top Korean words` = d$ko_top,
             `# English words` = d$en_n, `Top English words` = d$en_top, check.names = FALSE) })
  
  # ================================================ 2 감정 단어 보정 (지금 화면에서는 쓰지 않음)
  stg <- function(s) res$corr[[s]]
  output$flowtab <- renderTable(data.frame(
    Stage = c("Stage 0 · Before correction", "Stage 1 · Log correction", "Stage 2 · Smoothing (α = 2)"),
    `Issue / fix` = c(sprintf("Issue 1: chorus repetition counts one emotion up to %d times in a song · Issue 2: in songs with few emotion words, one word decides the emotion", res$corr$max_rep$n),
                      "Fix for issue 1: counts per form become ln(1 + count) (1× 0.69, 10× 2.40, 60× 4.11)",
                      "Fix for issue 2: (log value + 2 × mean share) ÷ (song total + 2); songs with fewer words move toward the mean"),
    `Avg share of top emotion (Melon · Billboard)` = sapply(c("raw", "log", "sm"), function(s) sprintf("%s · %s", pc(stg(s)$M$mt), pc(stg(s)$B$mt))),
    `Songs with one emotion at 100% (Melon · Billboard)` = sapply(c("raw", "log", "sm"), function(s) sprintf("%d · %d", stg(s)$M$n100, stg(s)$B$n100)), check.names = FALSE))
  output$a1t <- renderText(switch(input$stage, raw = "Stage 0, before correction: chorus repetition and few words inflate shares", log = "Stage 1, after log correction: exaggeration from chorus repetition shrank", sm = "Stage 2, after smoothing: extreme values in songs with few words disappeared"))
  output$a1d <- renderText(switch(input$stage, raw = "Emotion-word counts per song, turned into shares as they are.", log = "Hollow dots in the chart are values before correction.", sm = "Smoothing (α = 2, group-mean reference) applied to the log-corrected values. Hollow dots in the chart are log-corrected values."))
  output$a1vb <- renderUI({ s <- input$stage; cur <- stg(s); prev <- switch(s, raw = NULL, log = stg("raw"), sm = stg("log"))
  v <- function(g, k, f) paste0(f(cur[[g]][[k]]), if (!is.null(prev)) sprintf(" <small>(before %s)</small>", f(prev[[g]][[k]])) else "")
  vbox(list(c(v("M", "mt", pc), "Melon avg share of top emotion"), c(v("B", "mt", pc), "Billboard avg share of top emotion"),
            c(v("M", "n100", function(x) paste0(x, " songs")), "Melon songs with one emotion at 100%"), c(v("B", "n100", function(x) paste0(x, " songs")), "Billboard songs with one emotion at 100%"))) })
  output$a1plot <- renderPlot({ s <- input$stage; cur <- stg(s); prev <- switch(s, raw = NULL, log = stg("raw"), sm = stg("log"))
  d <- rbind(data.frame(e = E, g = "Melon", v = cur$M$mean), data.frame(e = E, g = "Billboard", v = cur$B$mean)); d$e <- factor(d$e, rev(E))
  pl <- ggplot(d, aes(v, e))
  if (!is.null(prev)) { dp <- rbind(data.frame(e = E, v = prev$M$mean), data.frame(e = E, v = prev$B$mean)); dp$e <- factor(dp$e, rev(E))
  pl <- pl + geom_point(data = dp, shape = 21, colour = COL[["ghost"]], fill = "white", size = 3.4, stroke = 1.2) }
  pl + geom_point(aes(colour = g), size = 3) + scale_colour_manual(values = c("Melon" = COL[["M"]], "Billboard" = COL[["B"]])) +
    scale_x_continuous(labels = function(x) paste0(x * 100, "%"), limits = c(0, .3)) + labs(x = "Average share", y = NULL) + theme_app() })
  output$a1ins <- renderUI({ s <- input$stage; C <- res$corr; cur <- C[[s]]
  it <- switch(s,
               raw = c(sprintf("The median number of emotion words per song is <b>%d</b> for Melon and <b>%d</b> for Billboard, and songs with 3 or fewer are <b>%s</b> and <b>%s</b>.", C$med_words["M"], C$med_words["B"], pc(C$few["M"]), pc(C$few["B"])),
                       sprintf("Songs with one emotion at 100%% number <b>%d</b> on Melon and <b>%d</b> on Billboard. Most are extreme values caused by having few words.", cur$M$n100, cur$B$n100),
                       sprintf("In one case, chorus repetition counted one emotion <b>%d times</b> in a single song (%s ‘%s’, %s).", C$max_rep$n, C$max_rep$artist, C$max_rep$title, C$max_rep$emo)),
               log = c(sprintf("The average share of the top emotion fell from <b>%s → %s</b> on Melon and <b>%s → %s</b> on Billboard. One emotion dominating a song too much became less common.", pc(C$raw$M$mt), pc(cur$M$mt), pc(C$raw$B$mt), pc(cur$B$mt)),
                       sprintf("The emotion that fell most is Romantic (<b>%s%%p</b>, <b>%s%%p</b>). Chorus repetition was concentrated most in love words.", pp(cur$M$mean[3] - C$raw$M$mean[3]), pp(cur$B$mean[3] - C$raw$B$mean[3])),
                       sprintf("Limitation: songs with one emotion at 100%% are unchanged (<b>%d</b>, <b>%d</b> songs). The problem of songs with few words is not solved by the log.", cur$M$n100, cur$B$n100)),
               sm = c(sprintf("Songs with one emotion at 100%% went from <b>%d → %d</b> on Melon and <b>%d → %d</b> on Billboard.", C$log$M$n100, cur$M$n100, C$log$B$n100, cur$B$n100),
                      sprintf("Songs whose top emotion is 70%% or more went from <b>%d → %d</b> on Melon and <b>%d → %d</b> on Billboard.", C$log$M$n70, cur$M$n70, C$log$B$n70, cur$B$n70),
                      "Group average shares barely change. Only extreme values of individual songs shrank, and the overall tendencies of the two charts are kept."))
  ins(it, "What we learned at this stage") })
  
  # ================================================ 3 분석 1 (지금 화면에서는 쓰지 않음)
  output$a3mix <- renderPlot({ o <- order(-K$mean); d <- data.frame(e = factor(E[o], rev(E[o])), v = K$mean[o], t = K$top[o])
  ggplot(d, aes(y = e)) + geom_col(aes(x = v), fill = COL[["M"]], width = .6) + geom_point(aes(x = t), colour = COL[["ink"]], size = 2.2) +
    geom_text(aes(x = pmax(v, t) + .01, label = pc(v)), hjust = 0, family = KFONT, size = 4) +
    scale_x_continuous(labels = function(x) paste0(x * 100, "%"), expand = expansion(c(0, .12))) + labs(x = NULL, y = NULL) + theme_app() })
  output$a3mixins <- renderUI({ m <- K$mean; s4 <- sum(m[c("Romantic", "Mournful", "Sad", "Brooding")])
  ins(c(sprintf("The emotion with the largest average share is Romantic at <b>%s</b>, followed by Mournful <b>%s</b>, Sad <b>%s</b> and Brooding <b>%s</b>.", pc(m[3]), pc(m[17]), pc(m[16]), pc(m[18])),
        sprintf("The 4 love-and-breakup emotions make up <b>%s</b> of the total. Songs whose top emotion is Romantic are <b>%s</b>.", pc(s4, 0), pc(K$top[3], 0)))) })
  # 가장 많이 변한 6개: 한 그래프에 색을 나눠 항상 표시
  ymax <- max(K$ym) * 1.05
  trend_lab <- function(e) { r <- tr[tr$emotion == e, ]; sprintf("%s  %s%%p/decade%s", e, pp(r$slope), if (r$q < .05) "" else " · not significant") }
  output$a3trend <- renderPlot({
    d <- do.call(rbind, lapply(def6, function(e) data.frame(year = res$years, v = K$ym[, e], e = e)))
    d$lab <- factor(d$e, def6, sapply(def6, trend_lab))
    ggplot(d, aes(year, v, colour = lab)) + geom_line(linewidth = 1) + geom_point(size = 1.6) +
      geom_smooth(method = "lm", se = FALSE, linetype = "dashed", linewidth = .6, formula = y ~ x) +
      scale_colour_manual(values = setNames(COL6, levels(d$lab))) + scale_y_continuous(labels = function(x) paste0(x * 100), limits = c(0, ymax)) +
      labs(x = NULL, y = "Average share (%)") + theme_app() + guides(colour = guide_legend(nrow = 2)) })
  # 나머지 12개: 체크한 감정마다 그래프 하나씩
  output$a3trendX <- renderPlot({ s <- rest12[rest12 %in% input$emoX]; req(length(s) > 0)
  d <- do.call(rbind, lapply(s, function(e) data.frame(year = res$years, v = K$ym[, e], e = e)))
  d$lab <- factor(d$e, s, sapply(s, trend_lab))
  ggplot(d, aes(year, v)) + geom_line(colour = COL[["M"]], linewidth = .9) + geom_smooth(method = "lm", se = FALSE, linetype = "dashed", colour = COL[["M"]], linewidth = .7, formula = y ~ x) +
    facet_wrap(~lab, ncol = 3) + scale_y_continuous(labels = function(x) paste0(x * 100), limits = c(0, ymax)) + labs(x = NULL, y = "Average share (%)") + theme_app() },
  height = function() { n <- sum(rest12 %in% input$emoX); if (n == 0) 1 else 230 * ceiling(n / 3) + 40 })
  output$a3desc <- renderUI({ sig <- tr[tr$q < .05, ]; up <- sig[sig$slope > 0, ]; dn <- sig[sig$slope < 0, ]; up <- up[order(-up$slope), ]; dn <- dn[order(dn$slope), ]
  big <- sig[which.max(abs(sig$slope)), ]; L <- function(x) paste(sprintf("%s (%s)", x$emotion, pp(x$slope)), collapse = ", "); flat <- tr$emotion[tr$q >= .05]
  ins(c(sprintf("Over 20 years, <b>%d</b> of the 18 emotions changed significantly, and the one that changed most is %s (<b>%s%%p</b>/decade).", nrow(sig), big$emotion, pp(big$slope)),
        paste0("<b>Rising</b>: ", L(up), "."), paste0("<b>Falling</b>: ", L(dn), "."),
        sprintf("Songs whose top emotion is Romantic went <b>%s → %s</b>, and songs whose top emotion is Dreamy went <b>%s → %s</b> (2006–10 → 2021–25).", pc(K$top_early[3], 0), pc(K$top_late[3], 0), pc(K$top_early[2], 0), pc(K$top_late[2], 0))),
      "K-pop's 20-year trends") })
  # 1-2 거리 그래프: 버튼 2개로 보기 전환 (dist = 두 평균의 거리, each = K-pop·빌보드 각각의 추세선)
  cvmode <- reactiveVal("dist")
  observeEvent(input$cv_dist, cvmode("dist")); observeEvent(input$cv_each, cvmode("each"))
  output$cvmode <- renderText(cvmode()); outputOptions(output, "cvmode", suspendWhenHidden = FALSE)
  output$cvhelp <- renderText(if (cvmode() == "dist") "Lower means more similar emotion mixes. Dashed line: trend line."
                              else sprintf("Yearly average share of the chosen emotion (%s). Red: K-pop, blue: Billboard, dashed lines: their trend lines.", input$cvemo))
  output$a2conv0 <- renderPlot({
    if (cvmode() == "dist") { d <- res$conv$tab
    ggplot(d, aes(year, full)) + geom_line(colour = COL[["M"]], linewidth = .9) + geom_point(colour = COL[["M"]]) +
      geom_smooth(method = "lm", se = FALSE, linetype = "dashed", colour = COL[["M"]], formula = y ~ x) + expand_limits(y = 0) + labs(x = NULL, y = "Distance (1 − cosine similarity)") + theme_app()
    } else { req(input$cvemo); e <- input$cvemo
    d <- rbind(data.frame(year = res$years, v = cv$ymK[, e], g = "K-pop"), data.frame(year = res$years, v = cv$ymB[, e], g = "Billboard"))
    ggplot(d, aes(year, v, colour = g)) + geom_line(linewidth = .9) + geom_point() +
      geom_smooth(method = "lm", se = FALSE, linetype = "dashed", formula = y ~ x) +
      scale_colour_manual(values = c("K-pop" = COL[["M"]], "Billboard" = COL[["B"]])) +
      scale_y_continuous(labels = function(x) paste0(x * 100), limits = c(0, NA)) + labs(x = NULL, y = sprintf("%s average share (%%)", e)) + theme_app() } })
  ctld <- reactive({ c2 <- res$conf$ctl[[input$ctl]]; sb <- res$conf$sig_base
  data.frame(e = tr$emotion[sb], a = tr$slope[sb], b = c2$slope[sb], keep = c2$q[sb] < .05) })
  output$a3ctl <- renderPlot({ d <- ctld(); d$e <- factor(d$e, d$e[order(-d$a)])
  ggplot(d, aes(y = e)) + geom_vline(xintercept = 0, colour = COL[["mute"]]) + geom_segment(aes(x = a, xend = b, yend = e, colour = keep), linewidth = 1.2, alpha = .5) +
    geom_point(aes(x = a), shape = 21, fill = "white", colour = COL[["mute"]], size = 3.2, stroke = 1.1) + geom_point(aes(x = b, colour = keep), size = 3.4) +
    geom_text(aes(x = .06, label = sprintf("%s %s", ifelse(keep, "remains", "gone"), pp(b))), hjust = 1, family = KFONT, size = 4) +
    scale_colour_manual(values = c(`TRUE` = COL[["M"]], `FALSE` = COL[["ghost"]]), labels = c(`TRUE` = "Still significant after control", `FALSE` = "Not significant after control")) +
    scale_x_continuous(labels = function(x) paste0(round(x * 100)), limits = c(-.05, .06)) + labs(x = "Change per decade (%p) · hollow dot = before control", y = NULL) + theme_app() })
  output$a3ctlcap <- renderText({ d <- ctld(); sprintf("Controlling for %s, %d of the %d significant trends remain.", if (input$ctl == "eng") "the English share" else "the English share + number of emotion words", sum(d$keep), nrow(d)) })
  output$realL <- renderUI({ d <- ctld(); p(HTML(paste(sprintf("%s <b>%s</b>", d$e[d$keep], pp(d$b[d$keep])), collapse = " · "))) })
  output$engL  <- renderUI({ d <- ctld(); p(HTML(paste(sprintf("%s %s → %s", d$e[!d$keep], pp(d$a[!d$keep]), pp(d$b[!d$keep])), collapse = " · "))) })
  output$a3ctlins <- renderUI({ ce <- res$conf$ctl$eng; sb <- res$conf$sig_base; lost <- tr$emotion[sb][ce$q[sb] >= .05]; rr <- function(e) ce$slope[ce$emotion == e]
  lost_all <- setdiff(tr$emotion[sb][res$conf$ctl$all$q[sb] >= .05], lost)
  ins(c(sprintf("Controlling for the English share, <b>%d</b> of the %d significant trends (%s) disappear. These emotions changed along with the growth of English lyrics.", length(lost), length(sb), paste(lost, collapse = ", ")),
        sprintf("The remaining <b>%d</b> are changes in K-pop lyrics themselves. The decline of Romantic actually gets larger (<b>%s → %s%%p</b>), and the decline of Sad (<b>%s</b>) and the rise of Dreamy (<b>%s</b>) stay the same.", length(sb) - length(lost), pp(tr$slope[3]), pp(rr("Romantic")), pp(rr("Sad")), pp(rr("Dreamy"))),
        sprintf("The rise in total positive emotions (<b>%s%%p</b> per decade) also shrinks to <b>%s%%p</b> (%s) once the English share is controlled for.", pp(K$pos_trend["slope"]), pp(res$conf$pos_eng["slope"]), pval(res$conf$pos_eng["p"])),
        sprintf("Controlling for the number of emotion words as well gives the same conclusion%s.", if (length(lost_all)) sprintf(" (only %s additionally disappear)", paste(lost_all, collapse = ", ")) else ""))) })
  output$a2conv <- renderPlot({ d <- res$conv$tab
  dl <- rbind(data.frame(year = d$year, v = d$full, s = "All K-pop"), data.frame(year = d$year, v = d$ko, s = "K-pop Korean words only"), data.frame(year = d$year, v = d$k0, s = "K-pop songs with 0% English only"))
  dl$s <- factor(dl$s, unique(dl$s))
  ggplot(dl, aes(year, v, colour = s)) + geom_line(linewidth = .9, na.rm = TRUE) + geom_smooth(data = subset(dl, s == "All K-pop"), method = "lm", se = FALSE, linetype = "dashed", formula = y ~ x) +
    scale_colour_manual(values = c(COL[["M"]], "#e8a19c", COL[["ink"]])) + labs(x = NULL, y = "Distance (1 − cosine similarity)") + expand_limits(y = 0) + theme_app() })
  # ================================================ 3 분석 2
  EM <- res$engemo
  output$emshare <- renderPlot({ d <- data.frame(e = E, v = EM$share); d$e <- factor(d$e, d$e[order(d$v)]); d$hi <- d$v > EM$total
  ggplot(d, aes(v, e, fill = hi)) + geom_col(width = .65) + geom_vline(xintercept = EM$total, linetype = "dashed") +
    geom_text(aes(label = pc(v)), hjust = -0.1, family = KFONT, size = 4) +
    scale_fill_manual(values = c(`TRUE` = COL[["M"]], `FALSE` = COL[["ghost"]]), guide = "none") +
    scale_x_continuous(labels = function(x) paste0(x * 100, "%"), expand = expansion(c(0, .15))) + labs(x = sprintf("English share among that emotion's words (dashed = all 18 emotions, %s)", pc(EM$total)), y = NULL) + theme_app() })
  output$emshareins <- renderUI({ s <- sort(EM$share, decreasing = TRUE); lo <- sort(EM$share); f <- function(v) paste(sprintf("%s <b>%s</b>", names(v), pc(v)), collapse = ", ")
  ins(c(sprintf("English words make up <b>%s</b> of all K-pop emotion words. By year, this rose from %s in %d to %s in %d.", pc(EM$total), pc(EM$yr[1], 0), res$years[1], pc(EM$yr[20], 0), res$years[20]),
        paste0("Emotions with a high English share: ", f(s[1:5]), ". Much higher than the overall average of ", pc(EM$total), "."),
        paste0("Emotions expressed almost only in Korean: ", f(lo[1:5]), "."),
        sprintf("<b>Gleeful has an English share of %s, over half.</b> This means that when K-pop expresses gleeful feelings, it uses English slightly more often than Korean.",
                pc(EM$share[["Gleeful"]])))) })
  output$emprof <- renderPlot({ P <- EM$prof; keys <- E[order(-P["en", ])][1:8]
  d <- do.call(rbind, lapply(c("en", "ko", "bb"), function(g) data.frame(g = g, e = keys, v = P[g, keys])))
  d$g <- factor(d$g, c("en", "ko", "bb"), c("K-pop English part", "K-pop Korean part", "Billboard")); d$e <- factor(d$e, rev(keys))
  ggplot(d, aes(v, e, fill = g)) + geom_col(position = position_dodge(width = .8), width = .75) +
    scale_fill_manual(values = c(COL[["M"]], "#f0b4b0", COL[["B"]])) + scale_x_continuous(labels = function(x) paste0(x * 100, "%")) + labs(x = "Share of that emotion among all emotion words of each part", y = NULL) + theme_app() })
  output$ratiocmp <- renderUI({ e <- "Romantic"
  p(HTML(sprintf("Even for the same ‘Romantic’, the two numbers answer different questions: 2-1 ‘English share among Romantic words’ = <b>%s</b> · 2-2 ‘Romantic share among all English emotion words’ = <b>%s</b>.",
                 pc(EM$share[[e]]), pc(EM$prof["en", e])))) })
  output$emprofins <- renderUI({ P <- EM$prof; g <- function(r, e) pc(P[r, e])
  ins(c(sprintf("K-pop's English part is more similar to Billboard than its Korean part (distance <b>%s</b> vs <b>%s</b>).", num(EM$d_en), num(EM$d_ko)),
        sprintf("Gleeful is %s in the English part, almost the same as Billboard (%s), while the Korean part has only %s.", g("en", "Gleeful"), g("bb", "Gleeful"), g("ko", "Gleeful")),
        sprintf("Instead, the English part has far more Romantic, <b>%s</b>, than Billboard (%s). This seems to be because English lyrics concentrate on chorus words like ‘love’ and ‘baby’.", g("en", "Romantic"), g("bb", "Romantic")),
        sprintf("Hopeful (%s vs %s) and Earnest (%s vs %s) remain lower than Billboard even when sung in English.", g("en", "Hopeful"), g("bb", "Hopeful"), g("en", "Earnest"), g("bb", "Earnest")))) })
  output$a4lang <- renderPlot({ P <- res$bucket$prof; keys <- c("Glad", "Sad", "Brooding", "Hopeful", "Earnest", "Gleeful", "Confident", "Dreamy", "Mournful")
  d <- do.call(rbind, lapply(rownames(P), function(g) data.frame(g = g, e = keys, v = P[g, keys]))); d$g <- factor(d$g, rownames(P)); d$e <- factor(d$e, rev(keys))
  ggplot(d, aes(v, e, colour = g)) + geom_point(size = 3.4) + scale_colour_manual(values = c(COL[["ghost"]], "#ec8a84", COL[["M"]], COL[["B"]])) +
    scale_x_continuous(labels = function(x) paste0(x * 100, "%")) + labs(x = "Average share", y = NULL) + theme_app() + guides(colour = guide_legend(nrow = 2)) })
  output$a4ins2 <- renderUI({ P <- res$bucket$prof; g <- function(r, e) pc(P[r, e])
  ins(c(sprintf("<b>Differences in Glad · Sad · Brooding move with language.</b> They are highest in K-pop with 0%% English (Glad <b>%s</b>, Sad <b>%s</b>, Brooding <b>%s</b>) and fall to Billboard levels in K-pop with 50%%+ English (<b>%s</b>, <b>%s</b>, <b>%s</b>; Billboard %s, %s, %s).",
                g(1, "Glad"), g(1, "Sad"), g(1, "Brooding"), g(3, "Glad"), g(3, "Sad"), g(3, "Brooding"), g(4, "Glad"), g(4, "Sad"), g(4, "Brooding")),
        sprintf("<b>The shortfall in Hopeful · Earnest is unrelated to language.</b> Even K-pop with 50%%+ English has Hopeful <b>%s</b> and Earnest <b>%s</b>, below Billboard (<b>%s</b>, <b>%s</b>).", g(3, "Hopeful"), g(3, "Earnest"), g(4, "Hopeful"), g(4, "Earnest")),
        sprintf("<b>English-heavy K-pop has more Gleeful · Confident than Billboard</b> (<b>%s</b> vs <b>%s</b>, <b>%s</b> vs <b>%s</b>).", g(3, "Gleeful"), g(4, "Gleeful"), g(3, "Confident"), g(4, "Confident")))) })
  
  # ================================================ 4 분석 3
  MT <- res$methods$m
  output$r1tab <- renderTable({
    ms <- c(cos = "Cosine similarity", top12 = "Top-1·2 emotion match", hyb = "Hybrid method")
    rows <- list(c("Top emotion matches (higher is better)", "same1"), c("Both top 1·2 match (higher is better)", "same12"), c("Emotion mix difference (lower is better)", "dist"),
                 c("Candidates tied for 1st (lower is better)", "ties"), c("Top 5 kept when α changes (higher is better)", "jac"), c("Max recommendations for one song (lower = less concentrated)", "maxhub"))
    f <- function(m, k) switch(k, same1 = pc(m$same1, 0), same12 = pc(m$same12, 0), dist = num(m$dist), ties = paste0(m$ties, " songs"), jac = sprintf("%.2f~%.2f", m$jac1, m$jac3), maxhub = paste0(m$maxhub, " times"))
    d <- data.frame(Metric = sapply(rows, `[`, 1), check.names = FALSE)
    for (m in names(ms)) d[[ms[[m]]]] <- sapply(rows, function(r) f(MT[[m]], r[2]))
    d })
  output$r1ins <- renderUI(ins(c(sprintf("The hybrid method matches the top emotion <b>%s</b> of the time while keeping the emotion mix difference (<b>%s</b>) almost as low as cosine (%s), so the app uses this method.", pc(MT$hyb$same1, 0), num(MT$hyb$dist), num(MT$cos$dist)),
                                 sprintf("Its limitation is concentration. The most recommended song is %s, appearing <b>%d times</b>.", MT$hyb$hub_song, MT$hyb$maxhub))))
  
  # ================================================ 4 분석 4
  LK <- res$link; cov <- LK$cov; cov10 <- cov[cov$n >= 10, ]; cov10 <- cov10[order(-cov10$ratio), ]
  EFOC <- "Earnest"   # 4-1 설명에서 예로 드는 감정 (고르는 상자를 없애고 고정)
  output$r2db <- renderPlot({ d <- cov10; d$e <- factor(d$emotion, rev(d$emotion)); d$hl <- d$emotion == EFOC
  ggplot(d, aes(y = e)) + geom_tile(data = subset(d, hl), aes(x = .105, width = .17, height = .9), fill = "#e3ecf0") +
    geom_segment(aes(x = bb, xend = melon, yend = e), colour = COL[["ghost"]], linewidth = 1.2) + geom_point(aes(x = bb), colour = COL[["B"]], size = 3.2) + geom_point(aes(x = melon), colour = COL[["M"]], size = 3.2) +
    geom_text(aes(x = .19, label = sprintf("%.2f", ratio)), hjust = 1, family = KFONT, size = 4) +
    coord_cartesian(xlim = c(.03, .19)) + labs(x = "Average distance to the 5 nearest songs (blue: among Billboard, red: to Melon)", y = NULL) + theme_app() })
  output$r2ins1 <- renderUI({ c1 <- cov[cov$emotion == EFOC, ]
  ins(c(sprintf("The average distance to the 5 nearest Melon songs is <b>%s</b>, versus <b>%s</b> among Billboard songs, a ratio of <b>%.2f</b> (overall %.2f).", num(c1$melon), num(c1$bb), c1$ratio, LK$all["nm"] / LK$all["nb"]),
        sprintf("Songs whose top emotion is %s number <b>%d</b> on Melon and <b>%d</b> on Billboard.", EFOC, c1$mel_n, c1$n),
        if (c1$ratio >= 1.35) "K-pop has few songs centered on this emotion, so the link is weak."
        else if (c1$ratio < 1) "K-pop has more songs centered on this emotion, so more similar songs can be found on Melon than among Billboard songs." else "Fairly similar songs can be found in K-pop too.")) })
  output$r2yr <- renderPlot({ d <- data.frame(year = res$years, v = LK$rate)
  ggplot(d, aes(year, v)) + geom_line(colour = COL[["M"]], linewidth = .9) + geom_smooth(method = "lm", se = FALSE, linetype = "dashed", colour = COL[["M"]], formula = y ~ x) +
    expand_limits(y = 0) + labs(x = NULL, y = "Avg recommendations per song") + theme_app() })
  output$r2eng <- renderPlot({ d <- LK$eng; d$g <- factor(sprintf("%s (%d songs)", d$group, d$n), rev(sprintf("%s (%d songs)", d$group, d$n)))
  ggplot(d, aes(rate, g)) + geom_col(fill = COL[["M"]], width = .6) + geom_text(aes(label = sprintf("%.1f×", rate)), hjust = -0.1, family = KFONT, size = 4) +
    scale_x_continuous(expand = expansion(c(0, .15))) + labs(x = NULL, y = NULL) + theme_app() })
  output$r2ins2 <- renderUI(ins(c(sprintf("More recent K-pop songs are recommended more often (<b>%+.1f times</b> per decade, %s).", LK$yr["slope"], pval(LK$yr["p"])),
                                  sprintf("But controlling for the English share weakens this year effect (t = %.1f → %.1f). Songs are recommended not because they are recent but because they have more English.", LK$yr["t"], LK$yr["t_adj"]),
                                  sprintf("K-pop with 50%%+ English is recommended <b>%.1f times</b> on average, and songs with 0%% English <b>%.1f times</b>.", LK$eng$rate[3], LK$eng$rate[1]))))
  
  # ================================================ 추천 기능: 화면 바꾸기
  observeEvent(input$go_f1, updateTabsetPanel(session, "recview", selected = "f1"))
  observeEvent(input$go_f2, updateTabsetPanel(session, "recview", selected = "f2"))
  observeEvent(input$to_f1, updateTabsetPanel(session, "recview", selected = "f1"))
  observeEvent(input$to_f2, updateTabsetPanel(session, "recview", selected = "f2"))
  observeEvent(input$home1, updateTabsetPanel(session, "recview", selected = "home"))
  observeEvent(input$home2, updateTabsetPanel(session, "recview", selected = "home"))
  
  # ================================================ 추천 기능 1: 장면 + 감정 → TOP 5
  f1 <- reactive({ req(input$f1_scene, input$f1_emo, input$f1_eng); sc_recommend(input$f1_scene, input$f1_emo, input$f1_eng) })
  output$f1_head <- renderUI({ r <- f1(); e <- sc_short(input$f1_emo)
  tagList(div(class = "svc-head", h3(sprintf("%s × %s", scn_en(input$f1_scene), e)),
              span(class = "mchip", sprintf("%d candidates (of %d songs in this scene)", r$n_pool, r$n_all)),
              span(class = "mchip", sprintf("English share %d–%d%%", input$f1_eng[1], input$f1_eng[2]))),
          p(class = "note", sprintf("The average %s share of this scene's songs is %s, and the average across the 1,298 K-pop songs with a dominant scene is %s.", e, pc(r$mean_all), pc(r$mean_kpop)))) })
  # 기능 1: 장면을 바꾸면 감정 칩 옆 점을 그 장면 기준으로 바꿈
  observeEvent(input$f1_scene, updateRadioButtons(session, "f1_emo", choiceNames = sc_emo_names(input$f1_scene), choiceValues = SC_EMO,
                                                  selected = isolate(input$f1_emo), inline = TRUE), ignoreInit = TRUE)
  # 기능 1: 고른 감정이 진한 노래가 드문 조합이면 안내 (TOP 5 평균 10% 미만)
  output$f1_warn <- renderUI({ r <- f1(); e <- input$f1_emo; req(nrow(r$top))
  v <- r$top[[e]]; if (mean(v) * 100 >= 10) return(NULL)
  low <- which(v < r$mean_kpop)
  div(class = "f1-warn", HTML(sprintf("⚠ Songs strong in %s are rare in this scene. The TOP 5 average is %s%s. Try another emotion. <a class='v8-go' data-go='ar1_3'>See good emotions to pick for each scene →</a>",
                                      sc_short(e), pc(mean(v)), if (length(low)) sprintf(" (song #%s below the K-pop average of %s)", paste(low, collapse = "·"), pc(r$mean_kpop)) else ""))) })
  output$f1_map <- renderPlot(sc_plot_f1_map(input$f1_scene, input$f1_emo, input$f1_eng), res = 96)
  output$a1_pool <- renderPlot(sc_plot_a1_pool(), res = 96)
  output$a1_fit <- renderPlot(sc_plot_a1_fit(), res = 96)
  output$f1_cards <- renderUI({ r <- f1(); e <- input$f1_emo
  if (!nrow(r$top)) return(div(class = "next", "No candidate songs in this English-share range. Try widening the range."))
  div(class = "mlist", lapply(seq_len(nrow(r$top)), function(i) { x <- r$top[i, ]; v <- unlist(x[SC_EMO]); top1 <- SC_EMO[which.max(v)]
  rec_card(i, x$title, x$artist, tile = sc_short(top1), tile_emo = top1,
           chips = c(x$year, scn_en(x$scene), sprintf("%s <b>%s</b>", sc_short(e), pc(x[[e]])), sprintf("English share %.0f%%", x$eng_pct))) })) })
  
  # ================================================ 장면 분석 (R/scene.R)
  output$p1scene <- renderTable(sc_category_table(), striped = TRUE)
  output$p1scene_cards <- renderUI(scene_cards(SC$cats))
  output$p1dict_cards <- renderUI(dict_cards(res$dict, EPAL))
  observeEvent(input$goto_rec, updateTabsetPanel(session, "d1tabs", selected = "rec"))
  output$sc_sumtab <- renderTable(SC_SUMTAB, sanitize.text.function = function(x) x)
  # 장면 분석 그래프: V8 목록의 함수마다 output$v8_<이름> 하나 (R/scene_v8_plots.R). res = 96으로 글자 크기를 시안과 맞춤
  # 'v8-go' 버튼(본문 ↔ 부록, 추천 기능 ↔ 부록): 누른 버튼의 data-go 값으로 탭을 열고 그 항목으로 스크롤
  observeEvent(input$v8_go, {
    g <- input$v8_go
    if (g %in% c("apx1", "apx2", "apx3", "apx4")) { updateTabsetPanel(session, "d1tabs", "apx"); updateTabsetPanel(session, "apx", "apx_scene") }
    if (g == "body") updateTabsetPanel(session, "d1tabs", "t3")
    if (g == "rec") updateTabsetPanel(session, "d1tabs", "rec")
    if (g %in% c("ar1", "ar1_3", "a2")) { updateTabsetPanel(session, "d1tabs", "apx"); updateTabsetPanel(session, "apx", "apx_rec")
      updateTabsetPanel(session, "apx_rec_tabs", if (g == "a2") "a2" else "ar1") }
    session$sendCustomMessage("v8scroll", if (g %in% c("apx1", "apx2", "apx3", "apx4", "ar1_3")) g else "top") })
  for (id in names(V8)) local({
    k <- id; output[[paste0("v8_", k)]] <- renderPlot(V8[[k]](), res = 96) })
  
  # DATA 2 TAB
  k <- d2_key
  month_axis <- list(title = "", tickmode = "array", tickvals = 1:12, ticktext = month.abb)
  
  # Tab 1: demand by month ----------------------------------------
  output$d2_demand_heat <- renderPlotly({
    df <- d2_demand_avg
    z <- t(sapply(D2_REGIONS, function(r) { d <- df[df$region == r, ]; 100 * (d$idx[order(d$month)] - 1) }))
    rng <- t(sapply(D2_REGIONS, function(r) { d <- df[df$region == r, ]; d <- d[order(d$month), ]
    sprintf("%+.0f%% to %+.0f%%", 100 * (d$lo - 1), 100 * (d$hi - 1)) }))
    lim <- max(abs(z))
    plot_ly(x = month.abb, y = D2_REGIONS, z = z, type = "heatmap", zmin = -lim, zmax = lim,
            colorscale = list(c(0, "#457B9D"), c(0.5, "#FFFFFF"), c(1, "#E76F51")),
            text = matrix(ifelse(round(z) == 0, "0%", sprintf("%+d%%", as.integer(round(z)))), nrow(z)), texttemplate = "%{text}",
            customdata = rng, colorbar = list(title = "vs average<br>month", ticksuffix = "%"),
            hovertemplate = "%{y}, %{x}: %{text} vs an average month<br>range over the years: %{customdata}<extra></extra>") %>%
      layout(xaxis = list(title = "", categoryorder = "array", categoryarray = month.abb),
             yaxis = list(title = "", autorange = "reversed")) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_season_table <- renderTable({
    d <- d2_season
    data.frame(Region = d$region,
               `Busy months (+10% or more)` = ifelse(d$busy == "none", "None: steady all year", sprintf("%s (peak %s %+.0f%%)", d$busy, month.abb[d$peak], 100 * d$peak_pct)),
               `Quiet months (−10% or less)` = ifelse(d$quiet == "none", "None: steady all year", sprintf("%s (lowest %s %+.0f%%)", d$quiet, month.abb[d$low], 100 * d$low_pct)),
               `Busiest ÷ quietest` = sprintf("%.2f×", d$ratio),
               check.names = FALSE)
  }, striped = TRUE, bordered = TRUE, spacing = "s", align = "l")
  
  output$d2_ratio_plot <- renderPlotly({
    d <- d2_season
    big <- d$ratio >= 1.4
    plot_ly(x = d$ratio, y = d$region, type = "bar", orientation = "h", showlegend = FALSE,
            marker = list(color = ifelse(big, "#E76F51", "#C9D3DA")),
            text = sprintf("%.2f×", d$ratio), textposition = "outside", cliponaxis = FALSE,
            textfont = list(size = 13, color = "#264653"),
            hovertemplate = "%{y}: busiest month = %{x:.2f}× the quietest month<extra></extra>") %>%
      layout(xaxis = list(title = "Busiest month ÷ quietest month (passengers per day)", range = c(1, 1.55), ticksuffix = "×"),
             yaxis = list(title = "", categoryorder = "array", categoryarray = rev(d$region)),
             margin = list(l = 10, t = 10), bargap = 0.35) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_ratio_text <- renderText({
    g <- function(r) d2_season[d2_season$region == r, ]
    am <- g("Americas"); eu <- g("Europe"); jp <- g("Japan")
    sprintf("Europe (%.2f×) and the Americas (%.2f×) have the biggest season in our data: their gap between the busiest and quietest month is almost three times Japan's (%.2f×).",
            eu$ratio, am$ratio, jp$ratio)
  })
  
  output$d2_repeat_plot <- renderPlotly({
    d <- d2_season
    big <- d$ratio >= 1.25
    plot_ly(x = d$r, y = d$region, type = "bar", orientation = "h", showlegend = FALSE,
            marker = list(color = ifelse(big, "#2A9D8F", "#C9D3DA")),
            text = sprintf("%.2f", d$r), textposition = "outside", cliponaxis = FALSE,
            textfont = list(size = 13, color = "#264653"),
            hovertemplate = paste0("%{y}: %{x:.2f} (", d$years, " years compared)<extra></extra>")) %>%
      layout(xaxis = list(title = "Same pattern every year? (1.0 = identical)", range = c(0, 1.12)),
             yaxis = list(title = "", categoryorder = "array", categoryarray = rev(d$region)),
             margin = list(l = 10, t = 10), bargap = 0.35) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_repeat_text <- renderText({
    big <- d2_season %>% filter(ratio >= 1.25)
    jp <- d2_season[d2_season$region == "Japan", ]; ne <- d2_season[d2_season$region == "Northeast Asia", ]
    sprintf("Yes, where there is a season: in the %d regions with clear busy and quiet months (%s) the pattern is almost the same every year (%.2f–%.2f). Japan (%.2f) and Northeast Asia (%.2f) are lower because they have almost no season to repeat: when every month is close to average, small one-off changes decide which month comes out a little higher.",
            nrow(big), paste(big$region, collapse = ", "), min(big$r), max(big$r), jp$r, ne$r)
  })
  
  output$d2_flat_text <- renderUI({
    jp <- d2_season[d2_season$region == "Japan", ]; ne <- d2_season[d2_season$region == "Northeast Asia", ]
    HTML(sprintf(paste0(
      "<b>Why Japan and Northeast Asia have no busy or quiet months:</b> people fly there in similar numbers in every season. ",
      "No month is even 10%% above or below the average (Japan: between %+.0f%% and %+.0f%%; Northeast Asia: between %+.0f%% and %+.0f%%), ",
      "so their year cannot be split into a busy season and a quiet season. For these routes there is no 'quiet month' problem to solve."),
      100 * jp$low_pct, 100 * jp$peak_pct, 100 * ne$low_pct, 100 * ne$peak_pct))
  })
  
  output$d2_focus_text <- renderUI({
    am <- d2_season[d2_season$region == "Americas", ]
    HTML(sprintf(paste0(
      "<b>Why we focus on the Americas next:</b> the question 'what happens to the planes in the quiet months?' only matters where there are clear quiet months. ",
      "The Americas have a big season (%.2f×) that comes back every year (%.2f), with January–March down to %+.0f%%, and Korean full-service airlines fly %.0f%% of the flights there."),
      am$ratio, am$r, 100 * am$low_pct, 100 * D2_AM_FSC_FLIGHT_SHARE))
  })
  
  # Tab 2: supply ----------------------------------------------------
  output$d2_supply_scatter <- renderPlotly({
    groups <- input$d2_scatter_groups
    validate(need(length(groups) > 0, "Select at least one group."))
    xr <- c(0.4, 2.5)
    p <- plot_ly() %>%
      add_lines(x = xr, y = xr, name = "Follows fully (1.0)", line = list(color = "grey50", dash = "dash"),
                hoverinfo = "skip") %>%
      add_lines(x = xr, y = c(1, 1), name = "No change (0)", line = list(color = "grey70", dash = "dot"),
                hoverinfo = "skip")
    for (g in groups) {
      df <- scatter_group(g)
      b <- response(df); a <- unname(coef(lm(log(fl_idx) ~ log(pax_idx), data = df))[1])
      xs <- exp(seq(log(min(df$pax_idx)), log(max(df$pax_idx)), length.out = 30))
      col <- D2_GROUP_COLORS[[g]]
      p <- p %>%
        add_markers(x = df$pax_idx, y = df$fl_idx, name = g, legendgroup = g,
                    marker = list(color = col, size = if (nrow(df) > 500) 5 else 8, opacity = if (nrow(df) > 500) 0.25 else 0.85),
                    text = sprintf("%s → %s, %s %d<br>passengers %.2f, flights %.2f", df$airline, df$airport,
                                   month.abb[df$month], df$year, df$pax_idx, df$fl_idx), hoverinfo = "text") %>%
        add_lines(x = xs, y = exp(a) * xs^b, name = sprintf("%s: %.2f", g, b), legendgroup = g,
                  line = list(color = col, width = 4), hoverinfo = "skip")
    }
    log_axis <- function(title) list(title = title, type = "log", range = log10(xr),
                                     tickvals = c(0.5, 0.75, 1, 1.5, 2), ticktext = c("0.5", "0.75", "1", "1.5", "2"))
    p %>% layout(xaxis = log_axis("Passengers (1 = the route's average month)"),
                 yaxis = log_axis("Flights (1 = the route's average month)"),
                 legend = list(orientation = "h", y = -0.18)) %>%
      config(displaylogo = FALSE)
  })
  
  output$d2_scatter_text <- renderText(sprintf(
    "Korean LCCs: when passengers rise 10%%, flights rise about %.0f%% (response %.2f), so the dots follow the diagonal. Korean full-service to the Americas: flights rise only about %.0f%% (%.2f), so the dots lie almost flat.",
    10 * k$resp_lcc, k$resp_lcc, 10 * k$resp_fsc_am, k$resp_fsc_am))
  
  output$d2_region_table <- renderTable(d2_region_table, striped = TRUE, bordered = TRUE, spacing = "s", align = "l")
  
  output$d2_region_note <- renderText(sprintf(
    "The gap stays (for example Japan %.2f vs %.2f), so it is not only a matter of region.",
    resp_of("Japan", "Korean LCC"), resp_of("Japan", "Korean full-service")))
  
  # Tab 3: transfer buffer -------------------------------------------
  output$d2_total_plot <- renderPlotly({
    ord <- c("Korean full-service", "Foreign airlines", "Korean LCC")
    panels <- lapply(ord, function(c) {
      d <- d2_total_year("Americas", c)
      first <- c == ord[1]
      plot_ly(x = as.character(d$year), y = 100 * d$q_l, type = "bar", name = "Local passengers only",
              legendgroup = "l", showlegend = first, marker = list(color = "#E76F51"),
              text = sprintf("%+.0f%%", 100 * d$q_l), textposition = "outside", cliponaxis = FALSE, textfont = list(size = 10),
              hovertemplate = paste0(c, ", %{x}: local only %{y:+.0f}%<extra></extra>")) %>%
        add_trace(y = 100 * d$q_a, name = "Local + transfer passengers", legendgroup = "a", showlegend = first,
                  marker = list(color = "#2A9D8F"), text = sprintf("%+.0f%%", 100 * d$q_a),
                  hovertemplate = paste0(c, ", %{x}: local + transfer %{y:+.0f}%<extra></extra>")) %>%
        layout(xaxis = list(title = list(text = sprintf("<b>%s</b>", c), font = list(size = 13)), type = "category",
                            categoryorder = "array", categoryarray = as.character(D2_SHARE_YEARS),
                            range = c(-0.5, length(D2_SHARE_YEARS) - 0.5)),
               yaxis = list(title = "Jan–Mar vs average month (%)", ticksuffix = "%", range = c(-48, 3),
                            zeroline = TRUE, zerolinecolor = "#576574"),
               annotations = if (c == "Korean LCC") list(list(
                 x = 0.5, y = -18, text = "No Korean LCC flights<br>to the Americas yet<br>(first: Air Premia, Oct 2022)",
                 showarrow = FALSE, font = list(size = 11, color = "#576574"))) else list())
    })
    subplot(panels, nrows = 1, shareY = TRUE, titleX = TRUE, margin = 0.03) %>%
      layout(barmode = "group", legend = list(orientation = "h", y = -0.22), bargap = 0.25, margin = list(t = 10)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_total_text <- renderText({
    f <- d2_total_year("Americas", "Korean full-service"); o <- d2_total_year("Americas", "Foreign airlines")
    l <- d2_total_year("Americas", "Korean LCC")
    sprintf("Korean full-service airlines: in all %d years transfer passengers make the January–March drop much smaller (on average %+.0f%% → %+.0f%%). Foreign airlines: smaller too (%+.0f%% → %+.0f%%). Korean LCCs (mostly Air Premia): no change (%+.0f%% → %+.0f%%), because almost none of their passengers transfer.",
            nrow(f), 100 * mean(f$q_l), 100 * mean(f$q_a), 100 * mean(o$q_l), 100 * mean(o$q_a), 100 * mean(l$q_l), 100 * mean(l$q_a))
  })
  
  # Why three airline types: transfer share by type and region
  output$d2_type_plot <- renderPlotly({
    df <- d2_transfer_type
    p <- plot_ly()
    for (c in D2_CARRIERS) {
      dc <- df[df$carrier == c, ]
      p <- p %>% add_trace(x = dc$region, y = 100 * dc$share, type = "bar", name = c,
                           marker = list(color = D2_CARRIER_COLORS[[c]]),
                           text = sprintf("%.0f%%", 100 * dc$share), textposition = "outside", cliponaxis = FALSE,
                           hovertemplate = paste0(c, "<br>%{x}: %{y:.0f}% of passengers transfer<extra></extra>"))
    }
    p %>% layout(barmode = "group", xaxis = list(title = "", categoryorder = "array", categoryarray = D2_REGIONS),
                 yaxis = list(title = "Passengers who transfer at Incheon (%)", range = c(0, 100 * max(df$share) * 1.2)),
                 legend = list(orientation = "h", y = -0.15), margin = list(t = 20)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_type_text <- renderText({
    a <- d2_transfer_all
    am <- d2_transfer_type[d2_transfer_type$region == "Americas", ]
    sprintf("All routes in 2025: %.0f%% of passengers transfer on Korean full-service airlines, %.0f%% on foreign airlines and only %.0f%% on Korean LCCs. On the Americas routes: %s.",
            100 * a$share[a$carrier == "Korean full-service"], 100 * a$share[a$carrier == "Foreign airlines"], 100 * a$share[a$carrier == "Korean LCC"],
            paste(sprintf("%s %.0f%%", am$carrier, 100 * am$share), collapse = ", "))
  })
  
  # How much of the swing transfer passengers remove, per region and airline type (5-year average, per day)
  output$d2_buffer_compare <- renderPlotly({
    df <- d2_total_all %>% arrange(removed)
    plot_ly(x = 100 * pmax(df$removed, 0), y = df$label, type = "bar", orientation = "h",
            marker = list(color = unname(D2_CARRIER_COLORS[df$carrier])),
            text = sprintf("%.0f%%", 100 * pmax(df$removed, 0)), textposition = "outside", cliponaxis = FALSE,
            textfont = list(color = "#264653"),
            hovertemplate = paste0("%{y}<br>swing, local only: ", sprintf("%.1f%%", 100 * df$sd_l),
                                   "<br>with transfers: ", sprintf("%.1f%%", 100 * df$sd_a),
                                   "<br>removed: %{x:.0f}% (", df$years, " years)<extra></extra>")) %>%
      layout(xaxis = list(title = "Share of the month-to-month swing removed by transfer passengers (%)", range = c(0, 100 * max(df$removed) * 1.25)),
             yaxis = list(title = "", categoryorder = "array", categoryarray = df$label, tickfont = list(size = 11)),
             margin = list(l = 10), bargap = 0.3,
             annotations = lapply(seq_along(D2_CARRIERS), function(i) list(
               x = 1, xref = "paper", y = 0.02 + 0.06 * (i - 1), yref = "paper", xanchor = "right", showarrow = FALSE,
               text = sprintf("<span style='color:%s'>■</span> %s", D2_CARRIER_COLORS[[D2_CARRIERS[i]]], D2_CARRIERS[i])))) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_compare_text <- renderText({
    d <- d2_total_all
    g <- function(r, c) d$removed[d$region == r & d$carrier == c]
    rest <- d %>% filter(region != "Americas")
    sprintf("Only the Americas have a real buffer: transfer passengers remove %.0f%% of the swing for Korean full-service airlines and %.0f%% for foreign airlines. Everywhere else it is at most %.0f%% (%s), because far fewer passengers transfer there (tab 2). Korean LCCs to the Americas: %.0f%%.",
            100 * g("Americas", "Korean full-service"), 100 * g("Americas", "Foreign airlines"),
            100 * max(rest$removed), rest$label[which.max(rest$removed)], 100 * max(0, g("Americas", "Korean LCC")))
  })
  
  # Tab 4: checks ------------------------------------------------------
  output$d2_checks_plot <- renderPlotly({
    df <- d2_checks
    checks <- levels(df$check)
    short <- c("Main result<br>(route by route)", "Without holiday<br>months", "All routes<br>added up")
    p <- plot_ly()
    for (g in D2_SCATTER_GROUPS) {
      d <- df[df$group == g, ]; d <- d[match(checks, d$check), ]
      p <- p %>% add_trace(x = short, y = d$slope, type = "scatter", mode = "lines+markers+text", name = g,
                           line = list(color = D2_GROUP_COLORS[[g]], width = 3,
                                       dash = if (g == "Korean full-service, Americas") "dash" else "solid"),
                           marker = list(color = D2_GROUP_COLORS[[g]], size = 11),
                           text = sprintf("%.2f", d$slope),
                           textposition = if (g %in% c("Korean LCC (all regions)", "Foreign airlines (all regions)")) "top center" else "bottom center",
                           textfont = list(color = D2_GROUP_COLORS[[g]]),
                           hovertemplate = paste0(g, "<br>%{x}: %{y:.2f}<extra></extra>"))
    }
    p %>% layout(xaxis = list(title = "", categoryorder = "array", categoryarray = short),
                 yaxis = list(title = "Supply response", range = c(0, 1.15)),
                 legend = list(orientation = "h", y = -0.2)) %>%
      config(displaylogo = FALSE, displayModeBar = FALSE)
  })
  
  output$d2_checks_text <- renderText({
    v <- function(g, i) d2_checks$slope[d2_checks$group == g & as.integer(d2_checks$check) == i]
    sprintf("Korean LCCs stay on top and full-service flights to the Americas at the bottom in all three ways. Adding up all routes even widens the gap (LCC %.2f, full-service to the Americas %.2f), because LCCs also pause whole routes in quiet months.",
            v("Korean LCC (all regions)", 3), v("Korean full-service, Americas", 3))
  })
  
  output$d2_limit_lcc <- renderText(sprintf(
    "Korean LCCs to the Americas are mostly one airline (Air Premia, %.0f%% of route-months), so 'LCCs have no buffer' rests on very few routes.", 100 * D2_YP_SHARE))
  
  # Key insight -------------------------------------------------------
  output$d2_insight_headline <- renderText(
    "Korean full-service airlines keep almost the same number of flights to the Americas all year, and their total passengers drop much less than local passengers in January–March, every year from 2018 to 2025: transfer passengers rise when local passengers fall. Long-haul LCCs have no such buffer.")
  
  output$d2_insight_boxes <- renderUI({
    layout_columns(
      col_widths = c(4, 4, 4), fill = FALSE,
      value_box(title = "Flights barely follow demand", value = sprintf("+%.0f%%", 10 * k$resp_fsc_am),
                p(sprintf("more flights when passengers rise 10%%, Korean full-service to the Americas (Korean LCCs: +%.0f%%)", 10 * k$resp_lcc)),
                theme = value_box_theme(bg = "#FFFFFF", fg = "#4A3222")),
      value_box(title = "Transfers shrink the swings", value = sprintf("%.0f%% → %.0f%%", 100 * k$tot_sd_l, 100 * k$tot_sd_a),
                p(sprintf("month-to-month swing in passengers, without → with transfer passengers (Korean full-service, Americas, %d-year average)", k$tot_years)),
                theme = value_box_theme(bg = "#FFFFFF", fg = "#8B5E3C")),
      value_box(title = "Quiet months run on transfers", value = sprintf("%s vs %s", pct(k$off_mean), pct(k$peak_mean)),
                p("transfer share: January–March vs September–October (5-year averages)"),
                theme = value_box_theme(bg = "#FFFFFF", fg = "#E76F51"))
    )
  })
  
  output$d2_insight_actions <- renderUI(tags$ul(
    class = "xp-findings",
    tags$li(strong("Long-haul LCCs: "), "with no transfer passengers to fill the gap, cut flights in January–March or find transfer partners. A new long-haul route should not start in the quiet season."),
    tags$li(strong("Full-service airlines: "), "sell transfer fares to fill January–March, and keep seats for local passengers in the busy months (September–October)")
  ))
  
  # AI TAB
  # Text is escaped first, then paragraphs are joined with line breaks (the tables show HTML)
  ai_cell <- function(...) paste(htmltools::htmlEscape(c(...)), collapse = "<br><br>")
  ai_labelled <- function(...) {
    x <- c(...)
    paste(sprintf("<b>%s:</b> %s", names(x), htmltools::htmlEscape(x)), collapse = "<br><br>")
  }
  
  output$ai_table <- renderTable({
    data.frame(
      Tab = c("PCA", "Data 1", "Data 2", "AI"),
      `R Shiny (AI vs Team)` = c(
        ai_cell("We came up with the analysis ideas: why only boots work well, the 5-check, one-vs-rest and same-scale t-tests. We checked the AI output, found bugs and asked for simpler explanations. We also chose what stays in the app and explained why sandals, shoes and slippers are hard to tell apart."),
        ai_cell("We discussed how to build on the topic from Project 2 and how to test the hypotheses we had set up. In Project 2 we looked at how much English had increased in Korean songs. This time we broadened the question to whether the emotions and scenes in the songs had also come to resemble pop songs. As we ran more analyses, the question itself shifted from 'Did K-pop get closer to pop?' to 'How did it get closer?', so we tied the emotion analysis and the scene analysis into one storyline. We then turned the key insights into a recommendation feature that finds K-pop songs from scene and emotion keywords or from a favorite pop song. We designed the UI to convey not only the results but also the analysis process behind them."),
        ai_cell("We cleaned the airport data, chose the topic and changed direction when the first idea (exit rate of new LCC routes) failed because seasonal routes had been counted as stopped. We checked every AI result, removed unverified claims and asked for 5 years of data instead of 1–2 years. Finally, we built the story (seasons > flights > transfer buffer > checks), chose the Americas focus and decided what stays in the app."),
        ai_labelled("PCA" = "AI improved the UI and built the Upload tab. It turned the team's ideas into code, ran the tests for tabs 2–4 and suggested standardising the PCs. It also wrote the example that explains it.", "Data 1" = "AI helped us find external resources to support our analysis. It also showed us results from several approaches to the same question, which we used as a reference when setting the direction of our analysis. When we reviewed the analysis as a whole, AI pointed out logical gaps and errors, and we recalculated from the original data to correct them. For the UI, we either refined it directly in R Shiny or first built several layout options in HTML, compared them, and then moved the chosen one into R code. AI helped us in both cases.", "Data 2" = "AI turned the team's analysis ideas into code and built the charts for tabs 1–5. It ran the calculations (supply response, transfer buffer, 5-year checks) and suggested clearer measures, such as passengers per day and \"busiest ÷ quietest month\". It drafted the explanations and rewrote them when the team found claims that were not backed by the data.")
      ),
      `Streamlit (AI vs Team)` = c(
        ai_cell("We gave AI our finished R Shiny code and the same data files, and explained which parts had to stay the same: the 64 × 64 grayscale images, the PC scores, the five-nearest-neighbour vote with its tie-break rule, and the saved accuracy results. When the Streamlit app was ready, we ran it ourselves and tested the same shoes as in the R Shiny app, including the tied-vote examples (IDs 26, 43, 575 and 2), to check that the Top 5 shoes, the predictions and the leave-one-out accuracies were the same. We also compared the eigenshoes, the category maps and the confusion matrix graph by graph. When something was different or an error appeared, we described the problem to AI and tested the fixed version again, until both apps gave the same results."),
        ai_cell("We gave AI the lyrics data files and our R Shiny Data 1 tab, and listed what the Streamlit version had to include: every analysis step, graph and table, and the song recommendation features. We then ran both apps with the same settings and checked that the numbers, graphs and recommendations were the same. We also made sure that the explanation texts and conclusions were the ones we had written for the R Shiny app, and asked AI to fix any differences we found."),
        ai_cell("We gave AI the cleaned route data and our R Shiny Data 2 tab, and explained the definitions it had to keep, such as local and transfer passengers, passengers per day and the years left out because of COVID. After the Streamlit app was built, we went through all five tabs and compared the key numbers with the R Shiny app: the size of the season in each region, the supply response of each airline type and the transfer buffer on the Americas routes. We checked that the graphs show the same patterns and that the questions, explanations and insights are the ones we wrote, and asked AI to correct anything that did not match."),
        ai_cell("AI wrote the whole Python Streamlit app from our R Shiny code. It translated the PCA (NumPy), the shoe search, the accuracy calculations and the method comparison, rebuilt the Data 1 and Data 2 analyses with pandas, redrew all interactive graphs with Plotly, turned the R Shiny controls into Streamlit widgets, and saved the heavy results to files so that the app loads quickly. It also fixed the errors we reported until the results matched the R Shiny app.")
      ),
      check.names = FALSE
    )
  }, striped = TRUE, bordered = TRUE, sanitize.text.function = function(x) x)
  
  output$ai_reflection <- renderTable({
    data.frame(
      Member = c("박선우", "송현정", "한우영", "신유진", "Florian Urthaler"),
      Reflection = c(
        ai_cell("AI mainly served as a tool for directly implementing my ideas into code. It also helped guide the data analysis process by exploring different analytical approaches and presenting visualizations of the results. However, some of the visualizations and explanations provided by AI contained errors, and the biggest issue was that its reasoning sometimes involved significant logical leaps. Therefore, rather than directly incorporating AI-generated results, it was essential to double-check whether the results actually supported the interpretations and conclusions. Through this experience, I learned that AI-generated outputs should not be trusted without critical evaluation."),
        ai_cell("In Data 2, AI helped me quickly explore the data, write the preprocessing code, compute statistics and build the graphs. But it often over-interpreted the results. It presented a small gap as a real effect, called local passengers \"Koreans\" although the data has no nationality, and counted seasonal routes as routes that had stopped. I found these problems by checking the numbers and graphs myself, and we tested them again with confidence intervals and several years of data.", "I also learned how much explanation matters. Because I worked on the analysis from the start, its flow felt obvious to me. But when I looked at analyses done by other team members, their flow sometimes felt awkward and their graphs were hard to read, and I realized my own analysis could look the same to others. So I added a question and a reason to each tab and turned the numbers into plain words. I learned that one definition can change a conclusion, that AI results must always be checked, and that a good analysis must be easy for others to follow."),
        ai_cell("On the PCA tab, I tried to raise our accuracy, especially for sandals, the category our app recognised worst. I tested several ideas: changing the vote, giving each category's best PCs (found with t-tests) more weight (a \"5-check\"), using only those PCs, and standardising the PCs, an idea AI suggested. Only standardising clearly helped (74.9% → 77.0%, or 77.8% with the 5-check), and sandals stayed near 60%. The reason was that sandals are mostly mistaken for slippers: their open straps and holes live in small PCs that the distance hardly hears, and even at the best K about half of a sandal's detail is lost. So the limit was in the 64 × 64 grayscale images, not in the voting rule. AI was very useful for coding and testing these ideas quickly, but it sometimes misunderstood my requests or explained things too technically, so I had to check every result. I learned to keep asking why a result came out that way instead of just trying another method.", "Data 2 was harder. Our first idea was to use the one-year exit rate of new LCC routes to find which routes help LCCs survive. But we forgot to separate seasonal routes, which fly only in some months, from routes that really stopped, so our conclusions were wrong and we had to find a new direction. AI also made mistakes here. It sometimes wrote explanations it had not checked in our data, or drew conclusions from only one or two years, and I had to stop it and ask for proof each time. We re-analysed the data and found something we could defend: Korean full-service airlines keep almost the same flights to the Americas all year because transfer passengers rise when local passengers fall, and this holds in every year from 2018 to 2025. Getting there after the first idea failed was the most rewarding part of the project. The biggest lesson was that AI is fast but not reliable on its own: every number has to be checked against the data, and we should only show an analysis when we can say why it matters."),
        ai_cell("I relied on AI a lot for the analysis in this project. It let me run calculations quickly and compare different ways of analyzing the same question, and it pointed out logical gaps when I tried to connect the results into one story. But the more results piled up, the harder it became to pull them together into a single insight. I had to accept that I couldn't use everything, and that an analysis that didn't fit the flow had to go, even when it felt like a waste. Visualization had its own problem. Results and graphs that felt connected to me, because I had done the analysis, looked full of logical jumps to someone seeing them for the first time. What helped most was explaining my analysis to a teammate who hadn't worked on it and listening to their feedback, and based on that I rebuilt almost every screen. I had packed several pieces of information into one graph to cut down the number of graphs, but was told it was hard to follow, so I split them up again. I first showed contributions as a percentage of the narrowed gap, but people said they had to do another calculation in their heads, so I switched everything to a single unit that makes sense at first glance. While polishing the explanations, I even found that I had misunderstood a measure I had created myself. Through all this, I realized how easily a graph can be read differently from what I intended and end up passing on distorted information. There were practical mistakes too: when linking Google Drive and Colab, I kept uploading files into a subfolder of the shared folder, so Colab couldn't find them, and I made this mistake several times.", "The biggest lesson from this project is that a visualization has to make sense to someone who knows nothing about the analysis, and that getting there takes countless rounds of revision and thought. Good analysis means linking one question to one graph and one conclusion so that a first-time reader can follow, rather than showing as many results as possible. The other big lesson was about how I use AI. I used to take AI output more or less at face value, but in this project I kept reviewing its answers until I actually understood them. Along the way I got better at checking what a result really measures before trusting it, making sure the numbers add up, and thinking ahead about how someone else will read a graph. If I simply follow the analysis AI suggests, it ends up driving the work, and I get plenty of results but no story. I need to set the questions and the direction myself, and use AI as a tool to calculate and check along the way."),
        ai_cell("Compared to Project 2, I used AI to deepen our PCA analysis—exploring how individual PCs separate shoe categories, testing weighted distance methods, and building clearer visuals to explain how and why PCA works. AI also helped me port the R Shiny app to Streamlit and manage our Git repository. While it occasionally overcomplicated layouts or missed R-to-Python library differences, refining its output gave me a much clearer grasp of what separates strong, question-driven analysis from superficial results while keeping our team's scope focused.")
      )
    )
  }, striped = TRUE, bordered = TRUE, sanitize.text.function = function(x) x)
  
  output$ai_contribution <- renderTable({
    data.frame(
      Member = c("박선우", "송현정", "한우영", "신유진", "Florian Urthaler"),
      Contribution = c(
        ai_cell("I was primarily responsible for the emotion analysis section of the Data1 tab. I used external resources to extract emotion-related keywords and created the emotion dataset through a process of refinement and adjustment. I then analyzed this data to identify key insights related to emotions. I was also responsible for implementing the song recommendation feature, which recommends songs when users choose a Billboard song. Additionally, I participated in discussions about revisions to the PCA section."),
        ai_cell("I restructured the PCA tab into an insight-driven flow (question > answer > graphs > what we learned) and analyzed why only boots were classified well, using score maps, difference images, t-statistics and a confusion matrix. I compared ways to improve classification by leave-one-out accuracy, added the photo upload tab and cached the results to speed up the app. In Data 2, I designed the research question and the flow of tabs 1–5, wrote the preprocessing script, and built the supply-response scatter plot (tab 2), checked the results three ways (tab 4) and wrote the key insight with actions for airlines (tab 5). Finally, I merged the code of each tab (PCA, Data 1 and Data 2) into one app and gave all tabs the same layout and design."),
        ai_cell("I collected the Melon year-end chart lyrics for 2014–2025 (12 years, 1,200 songs) by web crawling, and deployed the Streamlit version of our app on Streamlit Community Cloud through my GitHub repository. On the PCA tab, I worked with 송현정: I came up with ways to improve classification accuracy and applied them, filled in parts where the explanations were missing, renewed the UI and reorganised the content into clearer tabs, and looked for insights. For Data 2, I collected the Incheon Airport flight data for 2019–2025 and organised it into a CSV file. With 송현정, I worked out the topic of Data 2 and built the story and presentation flow, then made visualisations that fit the content of each tab and wrote the explanations for them."),
        ai_cell("I collected the Data 1 lyrics, extending the Melon year-end chart lyrics from 11 to 20 years through web crawling and newly collecting 20 years of Billboard lyrics. I was responsible for the scene analysis: I found the scenes in lyrics with an NMF topic model, designed an analysis that splits how much closer K-pop's emotions got to pop songs into four factors, checked the results in several ways, and drew the scene-side insights. I also designed how recommendation feature 1 picks songs, and designed and built its screen layout myself so it works like a real service. In the app, I built the scene analysis pages and added navigation such as a subtopic menu and appendix buttons. Throughout the project, I kept revising my analysis, explanations and graphs based on my teammates' feedback until they could be understood at a glance."),
        ai_cell("Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny app to Streamlit, managed the Git repository, and helped keep the team's analytical scope aligned.")
      )
    )
  }, striped = TRUE, bordered = TRUE, sanitize.text.function = function(x) x)
}

shinyApp(ui = ui, server = server)
