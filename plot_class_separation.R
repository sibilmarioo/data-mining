# Decision regions for caret models fitted with a numeric predictor data frame.
plot_class_separation <- function(models, predictors, observed, x, y) {
  predictors <- as.data.frame(predictors)
  if (length(x) != 1L || length(y) != 1L || identical(x, y) ||
      !all(c(x, y) %in% names(predictors)))
    stop("Select two distinct predictor names.")
  if (!all(vapply(predictors, is.numeric, logical(1))) ||
      !all(is.finite(as.matrix(predictors))))
    stop("Supply the complete numeric predictor data used for training.")
  if (length(observed) != nrow(predictors) || anyNA(observed))
    stop("Supply one observed class for each predictor row.")
  if (!length(models) || is.null(names(models)) || anyNA(names(models)) ||
      any(!nzchar(names(models))) || anyDuplicated(names(models)))
    stop("Supply a named list of fitted classifiers.")

  classes <- models[[1]]$levels
  if (length(classes) != 2L || !all(as.character(observed) %in% classes))
    stop("Supply a binary outcome with the fitted class labels.")
  axis_values <- function(z) {
    limits <- range(z)
    if (diff(limits) == 0) stop("Both plotted predictors must vary.")
    seq(limits[1], limits[2], length.out = 180L)
  }
  grid <- expand.grid(axis_x = axis_values(predictors[[x]]),
                      axis_y = axis_values(predictors[[y]]))
  reference <- as.data.frame(lapply(predictors, stats::median))
  newdata <- reference[rep(1L, nrow(grid)), , drop = FALSE]
  newdata[[x]] <- grid$axis_x
  newdata[[y]] <- grid$axis_y

  regions <- do.call(rbind, lapply(names(models), function(id) {
    fit <- models[[id]]
    if (!inherits(fit, "train") || !setequal(fit$levels, classes))
      stop(id, " must be a caret classifier with the same two classes.")
    pred <- stats::predict(fit, newdata = newdata, type = "raw")
    if (anyNA(pred)) stop(id, " produced missing predictions on the grid.")
    data.frame(grid, model = factor(id, levels = names(models)),
               predicted = factor(pred, levels = classes))
  }))
  points <- data.frame(axis_x = predictors[[x]], axis_y = predictors[[y]],
                       observed = factor(observed, levels = classes))

  ggplot2::ggplot() +
    ggplot2::geom_raster(data = regions,
      ggplot2::aes(x = axis_x, y = axis_y, fill = predicted)) +
    ggplot2::geom_point(data = points,
      ggplot2::aes(x = axis_x, y = axis_y, colour = observed, shape = observed),
      size = 1.6, alpha = 0.75) +
    ggplot2::facet_wrap(~ model, nrow = 1) +
    ggplot2::scale_fill_manual(values = c("#cde4f2", "#f9d9ae"), limits = classes) +
    ggplot2::scale_colour_manual(values = c("#14547b", "#934700"), limits = classes) +
    ggplot2::scale_shape_manual(values = c(16, 17), limits = classes) +
    ggplot2::labs(x = x, y = y, fill = "Predicted class",
                  colour = "Observed class", shape = "Observed class",
                  caption = "Regions hold other predictors at their training medians. Points show observed cases.") +
    ggplot2::theme_minimal() +
    ggplot2::theme(legend.position = "bottom", panel.grid = ggplot2::element_blank())
}
