test_that("forecast windows pair adjacent observations and use the latest input", {
  w <- temper:::make_forecast_windows(1:12, past = 3, future = 2, train_rate = 0.5)
  expect_equal(as.vector(w$x[1, ]), 1:3)
  expect_equal(as.vector(w$y[1, ]), 4:5)
  expect_equal(as.vector(w$x[2, ]), 2:4)
  expect_equal(as.vector(w$y[2, ]), 5:6)
  expect_equal(as.vector(w$new_x), 10:12)
  expect_gte(min(w$val_idx), max(w$train_idx) + 2)
})

test_that("single-step windows retain their matrix dimensions", {
  w <- temper:::make_forecast_windows(1:8, past = 1, future = 1, train_rate = 0.5)
  expect_equal(dim(w$x), c(7L, 1L))
  expect_equal(dim(w$y), c(7L, 1L))
  expect_equal(w$y[, 1], 2:8)
  expect_error(temper:::make_forecast_windows(1:3, 2, 1, 0.7), "too short")
})
test_that("predictor windows are aligned and scaling uses training history only", {
  p <- cbind(a = 1:15, b = 101:115)
  w <- temper:::make_predictor_windows(p, 15, past = 3, n_windows = 10,
                                      last_train = 4, offset = TRUE)
  expect_equal(w$train_last_row, 7L)
  expect_equal(unname(w$center), c(4, 104))
  expect_equal(as.vector(w$x[1, 1:3] * w$scale[1] + w$center[1]), 2:4)
  expect_equal(as.vector(w$new_x[1, 1:3] * w$scale[1] + w$center[1]), 13:15)
  changed <- p; changed[8:15, ] <- changed[8:15, ] * 100
  w2 <- temper:::make_predictor_windows(changed, 15, 3, 10, 4, TRUE)
  expect_equal(w$center, w2$center)
  expect_equal(w$x[1:4, ], w2$x[1:4, ])
  expect_error(temper:::make_predictor_windows(p[-1, ], 15, 3, 10, 4, TRUE), "one row")
  expect_error(temper:::make_predictor_windows(cbind(a=c(NA,1:14)), 15, 3, 10, 4, TRUE), "finite")
})
