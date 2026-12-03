## ----setup, include=FALSE-----------------------------------------------------
knitr::opts_chunk$set(eval = FALSE)

## -----------------------------------------------------------------------------
# library(temper)
# data(dummy_set, package = "temper")
# x <- tail(dummy_set$MSFT.Close, 600)

## -----------------------------------------------------------------------------
# fit <- temper(x, future = 10, verbose = FALSE)
# print(fit$plot)
# print(fit$loss)

## -----------------------------------------------------------------------------
# step10 <- fit$pred_funs$t10
# step10$qfun(c(0.1, 0.5, 0.9))  # quantiles on the original series scale
# step10$pfun(100)                  # probability at or below 100
# step10$rfun(100)                  # 100 random draws at horizon 10

## -----------------------------------------------------------------------------
# set.seed(123)
# paths <- fit$path_prediction(100)
# dim(paths)                        # 100 paths by 10 forecast horizons
# paths[1, ]                        # one complete path on the original scale

## -----------------------------------------------------------------------------
# fit <- temper(x, future = 10, transform = "differences",
#               diagnostics = TRUE, verbose = FALSE)
# details <- attr(fit, "diagnostics")
# dim(details$projected_paths)      # tree paths by horizon

