test_that("empirical distributions preserve ensemble values including singletons", {
  d <- temper:::empirical_forecast(c(1, 2, 4))
  expect_equal(d$qfun(c(0, .5, 1)), c(1, 2, 4))
  expect_equal(d$pfun(2), 2/3)
  expect_true(all(temper:::empirical_forecast(5)$rfun(20) == 5))
  expect_true(is.na(d$dfun(1)))
})

test_that("interval calibration uses only matured prior outcomes", {
  f <- data.frame(model = "x", origin = c(1:10, 11), horizon = 2,
                  actual = c(rep(2, 10), 100), median = 0, lower = -1, upper = 1)
  a <- temper:::calibrate_intervals(f, alpha = .25, window = 10, min_calibration = 3)
  expect_equal(a$calibration_n[11], 9L)
  expect_equal(a$calibration_multiplier[11], 2)
  expect_equal(a$calibrated_upper[11], 2)
  f$actual[10:11] <- -10000
  b <- temper:::calibrate_intervals(f, alpha = .25, window = 10, min_calibration = 3)
  expect_equal(a$calibration_multiplier[11], b$calibration_multiplier[11])
  expect_true(is.na(a$calibration_multiplier[1]))
})
