test_that("median shrinkage preserves spread and volatility adjustment rescales it", {
  d <- temper:::empirical_forecast(c(80, 100, 130))
  shifted <- temper:::affine_forecast(d, 100, 110, 1)
  expect_equal(shifted$qfun(c(0, .5, 1)), c(90, 110, 140))
  expect_equal(shifted$pfun(110), 2 / 3)
  widened <- temper:::affine_forecast(d, 100, 110, 2)
  expect_equal(widened$qfun(c(0, .5, 1)), c(70, 110, 170))
  expect_equal(temper:::affine_forecast(d, 100, 110, 0)$qfun(c(0, 1)), c(110, 110))
})

test_that("combining models weights each model rather than each tree", {
  fit <- function(paths, anchor = 100) {
    x <- list()
    attr(x, "diagnostics") <- list(distribution = "empirical", projected_paths = paths,
                                    last_observation = anchor)
    x
  }
  a <- fit(matrix(c(0, 2), ncol = 1))
  b <- fit(matrix(10, ncol = 1))
  d <- temper:::combine_temper(list(a, b))$pred_funs$t1
  expect_equal(d$pfun(c(0, 2, 10)), c(.25, .5, 1))
  expect_equal(d$qfun(c(0, .25, .5, .75, 1)), c(0, 0, 2, 10, 10))
  expect_true(is.na(d$dfun(0)))
  expect_equal(temper:::combine_temper(list(a, b), c(0, 1))$pred_funs$t1$qfun(.5), 10)
  expect_error(temper:::combine_temper(list(a, fit(matrix(10, ncol = 1), 99))), "same forecast horizon")
})

test_that("volatility factor uses the supplied history and handles constant data", {
  expect_equal(temper:::recent_volatility_factor(rep(100, 30), 5), 1)
  quiet_then_volatile <- 100 * cumprod(1 + c(rep(c(.001, -.001), 20), rep(c(.05, -.05), 5)))
  expect_gt(temper:::recent_volatility_factor(quiet_then_volatile, 10), 1)
  expect_error(temper:::recent_volatility_factor(c(0, 1:10), 5), "nonzero")
})

test_that("forecast calibration ignores outcomes not yet observed", {
  history <- data.frame(origin = 1:12, horizon = 2L, actual = 2,
                        median = 0, lower = -1, upper = 1)
  temper:::validate_calibration_history(history, 11, .25, 10, 3)
  d <- temper:::empirical_forecast(c(-1, 0, 1))
  a <- temper:::calibration_for_forecast(history, 11, 2, d, .25, 10, 3)
  expect_equal(a$n, 9L)
  expect_equal(a$multiplier, 2)
  history$actual[10:12] <- 1e6
  b <- temper:::calibration_for_forecast(history, 11, 2, d, .25, 10, 3)
  expect_equal(a, b)
  expect_error(temper:::validate_calibration_history(rbind(history, history[1, ]), 11, .25, 10, 3), "duplicate")
})

test_that("shrinkage selection ignores immature forecasts and requires enough history", {
  f <- data.frame(origin = 1:5, horizon = 2L, anchor = 10, median = 14,
                  actual = c(10, 10, 10, 1000, 1000))
  a <- temper:::select_shrinkage(f, as_of = 5, horizon = 2, min_history = 3)
  expect_equal(a$weight, 0)
  expect_equal(a$n, 3L)
  f$actual[4:5] <- -1000
  expect_equal(a, temper:::select_shrinkage(f, as_of = 5, horizon = 2, min_history = 3))
  expect_error(temper:::select_shrinkage(f, as_of = 5, horizon = 2, min_history = 4), "not enough")
})

test_that("horizon-specific models integrate median and volatility adjustments", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed() && tryCatch({torch::torch_tensor(1)$item(); TRUE}, error = function(e) FALSE),
              "Torch runtime unavailable")
  torch::torch_set_num_threads(1)
  x <- 100 + cumsum(rep(c(.3, -.2, .5, -.4), 20))
  args <- list(ts = x, horizons = c(1L, 3L), past = 4L, latent_dim = 2L,
               n_trees = 6L, depth = 2L, epochs = 1L, verbose = FALSE,
               distribution = "empirical", diagnostics = TRUE, leaf_init_scale = .01)
  base <- do.call(temper_horizons, args)
  args$shrinkage <- 0
  args$options_by_horizon <- list(h3 = list(shrinkage = 1))
  changed <- do.call(temper_horizons, args)
  expect_named(changed, c("h1", "h3"))
  expect_length(changed$h3$pred_funs, 3)
  for (h in c(1L, 3L)) {
    b <- base[[paste0("h", h)]]$pred_funs[[h]]$qfun(c(.1, .5, .9))
    s <- changed[[paste0("h", h)]]$pred_funs[[h]]$qfun(c(.1, .5, .9))
    expect_equal(s[2], if (h == 1) tail(x, 1) else b[2], tolerance = 1e-6)
    expect_equal(diff(s), diff(b), tolerance = 1e-6)
  }
  history <- data.frame(origin = 70:75, horizon = 1L, actual = 102,
                        median = 100, lower = 99, upper = 101)
  base_fit <- temper(x, future = 1, past = 4, latent_dim = 2, n_trees = 6,
                     depth = 2, epochs = 1, verbose = FALSE, distribution = "empirical",
                     diagnostics = TRUE, leaf_init_scale = .01, alpha = .25)
  cal_fit <- temper(x, future = 1, past = 4, latent_dim = 2, n_trees = 6,
                    depth = 2, epochs = 1, verbose = FALSE, distribution = "empirical",
                    diagnostics = TRUE, leaf_init_scale = .01, alpha = .25,
                    calibration_history = history, calibration_origin = length(x), calibration_min = 3)
  a <- attr(cal_fit, "diagnostics")$adjustments$t1
  expect_equal(a$n, 6L)
  expect_equal(a$multiplier, 2)
  base_q <- base_fit$pred_funs$t1$qfun(c(.25, .5, .75))
  cal_q <- cal_fit$pred_funs$t1$qfun(c(.25, .5, .75))
  expect_equal(cal_q, base_q[2] + 2 * (base_q - base_q[2]), tolerance = 1e-6)
  direct <- temper(x, future = 3, past = 4, latent_dim = 2, n_trees = 6,
                   depth = 2, epochs = 1, verbose = FALSE, distribution = "empirical",
                   diagnostics = TRUE, leaf_init_scale = .01, encoder = "direct")
  pooled <- temper:::combine_temper(list(base$h3, direct))
  expected <- c(attr(base$h3, "diagnostics")$projected_paths[, 3],
                attr(direct, "diagnostics")$projected_paths[, 3])
  expect_equal(pooled$pred_funs$t3$qfun(c(.1, .5, .9)),
               as.numeric(quantile(expected, c(.1, .5, .9), type = 1)), tolerance = 1e-6)
  expect_error(temper:::temper_horizons(x, c(1, 1), past = 4, latent_dim = 2), "unique")
})
