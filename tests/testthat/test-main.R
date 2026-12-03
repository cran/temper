# tests/testthat/test-temper.R
library(testthat)
library(temper)

has_working_torch <- function() {
  if (!requireNamespace("torch", quietly = TRUE) || !torch::torch_is_installed()) return(FALSE)
  tryCatch({
    torch::torch_tensor(1)$item()
    TRUE
  }, error = function(e) FALSE)
}

skip_if_no_working_torch <- function() {
  testthat::skip_if_not_installed("torch")
  testthat::skip_if_not(
    has_working_torch(),
    "Skipping because torch runtime/Lantern is unavailable."
  )
}

set.seed(42)

## 1 ─ Structure --------------------------------------------------------------
test_that("temper returns all expected components", {
  skip_if_no_working_torch()

  torch_manual_seed(666)
  torch_set_num_threads(1)

  fit <- temper(
    ts         = dummy_set$MSFT.Close,
    future     = 2,
    past       = 3,
    latent_dim = 2,
    n_trees    = 30,
    depth      = 4,
    epochs     = 1,           # keeps runtime tiny
    train_rate = 0.5,
    verbose    = FALSE,
    seed = 12
  )

  expect_type(fit, "list")
  expect_named(fit,
               c("loss", "pred_funs", "plot", "time_log", "path_prediction"),
               ignore.order = TRUE)

  expect_length(fit$pred_funs, 2)
  expect_s3_class(fit$plot, "ggplot")
  expect_identical(class(fit$time_log)[1], "Period")
})

## 2 ─ Reproducibility --------------------------------------------------------
test_that("temper is deterministic given the same seed", {
  skip_if_no_working_torch()

  torch_manual_seed(666)
  torch_set_num_threads(1)

  fit1 <- temper(ts = dummy_set$TSLA.Close, future = 3, past = 10,
                 latent_dim = 2, n_trees = 30, depth = 4, optimizer = "adagrad",
                 epochs = 1, seed = 12, verbose = FALSE)

  fit2 <- temper(ts = dummy_set$TSLA.Close, future = 3, past = 10,
                 latent_dim = 2, n_trees = 30, depth = 4, optimizer = "adagrad",
                 epochs = 1, seed = 12, verbose = FALSE)

  med1 <- fit1$pred_funs$t3$pfun(0.5)
  med2 <- fit2$pred_funs$t3$pfun(0.5)

  expect_equal(med1, med2, tolerance = 1e-3)
})

## 3 ─ Date handling ----------------------------------------------------------
test_that("temper accepts an explicit Date index", {
  skip_if_no_working_torch()

  torch_manual_seed(666)
  torch_set_num_threads(1)

  expect_error(
    temper(ts = dummy_set$MARA.Close, future = 2, past = 10,
           latent_dim = 2, n_trees = 30, depth = 4, optimizer = "rprop",
           epochs = 1, dates = dummy_set$dates, verbose = FALSE, seed = 12),
    regexp = NA                         # i.e. *no* error expected
  )
})


test_that("all transformations fit and return original-scale forecasts", {
  skip_if_no_working_torch()
  torch::torch_set_num_threads(1)
  series <- 10 + sin(seq_len(45) / 4) + seq_len(45) / 20
  for (method in c("levels", "differences", "returns")) {
    fit <- temper(series, future = 2, past = 4, latent_dim = 2, n_trees = 6,
                  depth = 2, n_bases = 2, epochs = 1, verbose = FALSE,
                  transform = method, standardize = TRUE, loss_scale = "original")
    expect_length(fit$pred_funs, 2)
    expect_true(all(is.finite(fit$pred_funs[[1]]$qfun(c(0.1, 0.5, 0.9)))))
  }
  expect_error(temper(c(NA_real_, series), 2, 4, 2, verbose = FALSE), "start")
})
test_that("rolling evaluation accepts temper forecasts", {
  skip_if_no_working_torch()
  torch::torch_set_num_threads(1)
  series <- 10 + sin(seq_len(45) / 4) + seq_len(45) / 20
  model <- function(ts, future) temper(ts, future, past = 4, latent_dim = 2,
    n_trees = 6, depth = 2, n_bases = 2, epochs = 1, verbose = FALSE,
    transform = "differences", standardize = TRUE)
  result <- temper:::rolling_evaluate(series, origins = c(30, 35), future = 2,
                             models = list(temper = model), draws = 50)
  expect_equal(nrow(result$forecasts), 4)
  expect_true(all(is.finite(result$summary$crps)))
})
test_that("original-scale CRPS projects paths before scoring", {
  skip_if_no_working_torch()
  pred <- torch::torch_tensor(array(c(1, 2), dim = c(1, 2, 1)))
  target <- torch::torch_tensor(matrix(c(2, 3), nrow = 1))
  loss <- temper:::forecast_crps(pred, target, 10, "differences", 0, 1, "original")
  expect_equal(loss$item(), 1.5, tolerance = 1e-6)
  loss <- temper:::forecast_crps(pred, target, 10, "levels", 0, 1, "original")
  expect_equal(loss$item(), 1, tolerance = 1e-6)
})
test_that("normalized training returns empirical distribution and diagnostics", {
  skip_if_no_working_torch()
  torch::torch_set_num_threads(1)
  series <- 10 + sin(seq_len(45) / 4) + seq_len(45) / 20
  for (method in c("levels", "differences", "returns")) {
    fit <- temper(series, future = 2, past = 4, latent_dim = 2, n_trees = 6,
      depth = 2, epochs = 1, verbose = FALSE, transform = method,
      standardize = TRUE, loss_scale = "original", distribution = "empirical",
      normalize_loss = TRUE, diagnostics = TRUE)
    expect_equal(dim(attr(fit, "diagnostics")$projected_paths), c(6L, 2L))
    expect_true(all(is.finite(fit$pred_funs[[1]]$qfun(c(.1, .9)))))
  }
})
test_that("leaf initialization can be scaled without changing the mask", {
  skip_if_no_working_torch()
  torch::torch_manual_seed(17)
  baseline <- temper:::sdtree_module(input_dim = 2, depth = 2, out_dim = 3)
  torch::torch_manual_seed(17)
  smaller <- temper:::sdtree_module(input_dim = 2, depth = 2, out_dim = 3, leaf_init_scale = .01)
  expect_equal(as.array(smaller$leaf), as.array(baseline$leaf) * .01, tolerance = 1e-6)
  expect_equal(as.array(smaller$mask_layer$log_alpha), as.array(baseline$mask_layer$log_alpha))
  expect_error(temper(rep(1, 40), 2, 4, 2, leaf_init_scale = -1), "leaf_init_scale")
})
test_that("autoencoder and direct forest fit with optional predictors", {
  skip_if_no_working_torch()
  torch::torch_set_num_threads(1)
  ts <- 10 + sin(seq_len(45) / 4) + seq_len(45) / 20
  pred <- cbind(index = seq_along(ts), cycle = cos(seq_along(ts) / 4))
  for (encoder in c("autoencoder", "direct")) for (use_pred in c(FALSE, TRUE)) {
    fit <- temper(ts, future = 2, past = 4, latent_dim = 2, n_trees = 6,
       depth = 2, epochs = 1, verbose = FALSE, distribution = "empirical",
       leaf_init_scale = .01, encoder = encoder,
       predictors = if (use_pred) pred else NULL, diagnostics = TRUE)
    expect_length(fit$pred_funs, 2)
    expect_true(all(is.finite(fit$pred_funs[[1]]$qfun(c(.1,.5,.9)))))
    expect_identical(attr(fit, "diagnostics")$encoder, encoder)
  }
})
test_that("fitting restores the caller's Torch thread setting", {
  skip_if_no_working_torch()
  old_threads <- torch::torch_get_num_threads()
  on.exit(torch::torch_set_num_threads(old_threads), add = TRUE)
  torch::torch_set_num_threads(3L)
  expect_error(temper(numeric(), future = 1, verbose = FALSE), "ts must")
  expect_equal(torch::torch_get_num_threads(), 3L)
  fit <- temper(100 + seq_len(40), future = 1, past = 3, n_trees = 2,
                depth = 1, epochs = 1, verbose = FALSE)
  expect_type(fit, "list")
  expect_equal(torch::torch_get_num_threads(), 3L)
})

test_that("path prediction samples complete adjusted empirical paths", {
  skip_if_no_working_torch()
  series <- 10 + sin(seq_len(45) / 4) + seq_len(45) / 20
  for (distribution in c("empirical", "mixture")) {
    fit <- temper(series, future = 3, past = 4, latent_dim = 2, n_trees = 6,
                  depth = 2, n_bases = 2, epochs = 1, verbose = FALSE,
                  distribution = distribution, diagnostics = TRUE,
                  shrinkage = .5, volatility_window = 10)
    source <- attr(fit, "diagnostics")$projected_paths
    set.seed(123)
    paths <- fit$path_prediction(50)
    set.seed(123)
    expect_identical(paths, fit$path_prediction(50))
    expect_equal(dim(paths), c(50L, 3L))
    expect_identical(colnames(paths), c("t1", "t2", "t3"))
    expect_true(all(apply(paths, 1, function(x)
      any(apply(source, 1, function(y) isTRUE(all.equal(unname(x), unname(y))))))))
    expect_equal(dim(fit$path_prediction(0)), c(0L, 3L))
    for (n in list(-1, .5, NA, Inf, "2", c(1, 2)))
      expect_error(fit$path_prediction(n), "non-negative integer")
  }
  single <- temper(series, future = 1, past = 4, latent_dim = 2, n_trees = 1,
                   depth = 1, epochs = 1, verbose = FALSE)
  expect_equal(dim(single$path_prediction(1)), c(1L, 1L))
  expect_equal(dim(single$path_prediction(0)), c(0L, 1L))
})
test_that("temper is the only exported function", {
  expect_identical(getNamespaceExports("temper"), "temper")
})
