test_that("transformations and inverse paths preserve the original scale", {
  expect_equal(temper:::transform_series(c(2, 4, 6), "returns"), c(1, 0.5))
  expect_equal(temper:::transform_series(c(-1, 0, 3), "differences"), c(1, 3))
  expect_equal(temper:::transform_series(c(-1, 0, 3), "levels"), c(-1, 0, 3))
  expect_error(temper:::transform_series(c(0, 1), "returns"), "zero")
  paths <- matrix(c(1, 2, 3, 4), nrow = 2)
  expect_equal(temper:::project_forecasts(paths, 10, "differences"), rbind(c(11, 13), c(13, 17)))
  expect_equal(temper:::project_forecasts(paths, 10, "levels"), t(paths))
  expect_equal(temper:::project_forecasts(matrix(c(0.1, 0.2), ncol = 1), 100, "returns"), matrix(c(110, 132), nrow = 1))
})

test_that("rolling evaluation uses past data and scores final distributions", {
  model <- function(ts, future) {
    point <- tail(ts, 1)
    list(pred_funs = replicate(future, list(qfun = function(p) rep(point, length(p)),
                                               rfun = function(n) rep(point, n)), simplify = FALSE))
  }
  result <- temper:::rolling_evaluate(1:10, origins = c(5, 7), future = 2, models = list(naive = model), draws = 10)
  expect_equal(result$forecasts$anchor, c(5, 5, 7, 7))
  expect_equal(result$summary$mae, c(1, 2))
  expect_equal(result$summary$rmse, c(1, 2))
  expect_equal(result$summary$crps, c(1, 2))
  expect_equal(result$summary$coverage, c(0, 0))
  expect_equal(result$summary$interval_width, c(0, 0))
  expect_error(temper:::rolling_evaluate(1:10, 9, 2, list(naive = model)), "origins")
})
