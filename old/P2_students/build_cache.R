# Build the PCA and leave-one-out caches on your OWN computer.
# Run from your Chipmunk project root: source("build_cache.R")
# Requires the original data/shoes/ PNGs and data/shoes_meta.csv.

build_chipmunk_caches <- function(include_accuracy = TRUE) {
  previous <- Sys.getenv("CHIPMUNK_BUILD_CACHE", unset = NA_character_)
  on.exit({
    if (is.na(previous)) Sys.unsetenv("CHIPMUNK_BUILD_CACHE")
    else Sys.setenv(CHIPMUNK_BUILD_CACHE = previous)
  }, add = TRUE)
  Sys.setenv(CHIPMUNK_BUILD_CACHE = "1")

  app_environment <- new.env(parent = globalenv())
  sys.source("app.R", envir = app_environment)
  message("PCA cache ready: generated/cache/pca_cache_unified_v2.rds")

  if (include_accuracy) {
    message("Building/loading leave-one-out accuracy cache locally...")
    app_environment$compute_loo_accuracy(function(k) {
      if (k %% 10L == 0L) message("Accuracy progress: K = ", k)
    })
    message("Accuracy cache ready: generated/cache/loo_accuracy.rds")
  }

  wanted <- c("generated/cache/pca_cache_unified_v2.rds",
              "generated/cache/loo_accuracy.rds")
  status <- file.info(wanted)
  print(data.frame(file = wanted,
                   exists = file.exists(wanted),
                   size_MiB = round(status$size / (1024^2), 2)),
        row.names = FALSE)
  invisible(wanted)
}

build_chipmunk_caches(include_accuracy = TRUE)
