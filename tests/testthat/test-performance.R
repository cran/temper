test_that("sorted CRPS matches the pairwise loss and gradient", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed() && tryCatch({ torch::torch_tensor(1)$item(); TRUE }, error = function(e) FALSE))
  torch::torch_set_num_threads(1)
  pairwise <- function(pred, target) {
    term1 <- torch::torch_abs(pred - target$unsqueeze(3))$mean(dim = 3)
    diff <- torch::torch_abs(pred$unsqueeze(4) - pred$unsqueeze(3))
    (term1 - 0.5 * diff$mean(dim = c(3, 4)))$mean()
  }
  for (m in c(1L, 3L, 10L)) for (ties in c(FALSE, TRUE)) {
    torch::torch_manual_seed(20)
    data <- torch::torch_randn(2, 4, m)
    if (ties && m > 1L) data[, , 2] <- data[, , 1]
    target <- torch::torch_randn(2, 4)
    a <- data$clone()$requires_grad_(TRUE)
    b <- data$clone()$requires_grad_(TRUE)
    old <- pairwise(a, target); new <- temper:::nnf_crps_ensemble(b, target)
    old$backward(); new$backward()
    expect_equal(new$item(), old$item(), tolerance = 1e-6)
    expect_equal(as.array(b$grad), as.array(a$grad), tolerance = 1e-6)
  }
})

test_that("public defaults match the tested forecasting configuration", {
  defaults <- formals(temper::temper)
  expect_equal(defaults$past, 20)
  expect_equal(defaults$latent_dim, 5)
  expect_equal(defaults$epochs, 60)
  expect_equal(defaults$batch, 256)
  expect_equal(defaults$patience, 61)
  expect_equal(defaults$leaf_init_scale, .01)
  expect_equal(eval(defaults$distribution)[1], "empirical")
})

test_that("batched forest matches tree outputs and gradients", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed() && tryCatch({ torch::torch_tensor(1)$item(); TRUE }, error = function(e) FALSE))
  torch::torch_set_num_threads(1)
  for (nt in c(1L, 4L)) for (training in c(FALSE, TRUE)) {
    torch::torch_manual_seed(11)
    forest <- temper:::neural_decision_forest(nt, input_dim = 3, depth = 2, out_dim = 2)
    if (training) forest$train() else forest$eval()
    x <- torch::torch_randn(5, 3, requires_grad = TRUE)
    torch::torch_manual_seed(17)
    ref <- torch::torch_stack(lapply(forest$trees, function(tree) tree(x)), dim = 3)
    ref$sum()$backward()
    x_grad <- as.array(x$grad)
    grads <- lapply(forest$parameters, function(p) tryCatch(as.array(p$grad), error = function(e) NULL))
    forest$zero_grad(); x$grad$zero_()
    torch::torch_manual_seed(17)
    actual <- forest(x)
    actual$sum()$backward()
    expect_equal(as.array(actual), as.array(ref), tolerance = 1e-6)
    expect_equal(as.array(x$grad), x_grad, tolerance = 1e-6)
    for (j in seq_along(grads)) {
      if (!is.null(grads[[j]])) expect_equal(as.array(forest$parameters[[j]]$grad), grads[[j]], tolerance = 1e-6)
    }
  }
})
