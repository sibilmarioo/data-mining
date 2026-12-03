# Predict on test-set rows using a named list of caret::train classifiers.
test_class_predictions <- function(models, testC, observed, event) {
  if (inherits(models, "train")) models <- list(Model = models)
  if (!is.list(models) || !length(models) ||
      !all(vapply(models, inherits, logical(1), what = "train")))
    stop("Supply a caret train classifier or a named list of them.")
  ids <- names(models)
  if (is.null(ids) || anyNA(ids) || any(!nzchar(ids)) || anyDuplicated(ids))
    stop("Give each model a unique, nonempty name.")
  n <- NROW(testC)
  if (!n || !is.atomic(observed) || !is.null(dim(observed)) ||
      length(observed) != n || anyNA(observed))
    stop("Supply one nonmissing observed class per test row, in testC order.")
  if (!is.character(event) || length(event) != 1L || is.na(event))
    stop("event must be a single class name.")

  classes <- models[[1L]]$levels
  if (!(event %in% classes) || !all(as.character(observed) %in% classes))
    stop("event and observed must use the class names from training.")
  truth <- factor(as.character(observed), levels = classes)
  rows <- lapply(ids, function(id) {
    fit <- models[[id]]
    if (!identical(fit$modelType, "Classification") ||
        !setequal(fit$levels, classes))
      stop(id, " must be a classifier fitted to the same outcome classes.")
    prob <- tryCatch(
      stats::predict(fit, newdata = testC, type = "prob", na.action = stats::na.pass),
      error = function(e) stop(id, " could not predict probabilities: ",
                               conditionMessage(e), call. = FALSE)
    )
    if (!event %in% colnames(prob)) stop(id, " has no probability column for ", event)
    p <- prob[, event]
    label <- stats::predict(fit, newdata = testC, type = "raw", na.action = stats::na.pass)
    if (!is.numeric(p) || length(p) != n || length(label) != n ||
        any(!is.finite(p)) || any(p < 0 | p > 1) || !all(label %in% classes))
      stop(id, " must return a valid probability and class for every test row.")
    data.frame(test_row = seq_len(n), model = factor(id, levels = ids),
               observed = truth, predicted = factor(label, levels = classes),
               event = event, probability = p)
  })
  do.call(rbind, rows)
}

# One row of panels per model and one column per observed outcome class.
plot_test_probabilities <- function(data, model = NULL, binwidth = 0.05) {
  if (!is.null(model)) {
    if (!length(model) || !all(model %in% data$model)) stop("Unknown or empty model selection.")
    data <- data[data$model %in% model, , drop = FALSE]
    data$model <- droplevels(data$model)
  }
  event <- unique(data$event)
  if (length(event) != 1L) stop("Plot probabilities for one event class at a time.")
  if (!is.numeric(binwidth) || length(binwidth) != 1L ||
      !is.finite(binwidth) || binwidth <= 0 || binwidth > 1)
    stop("binwidth must be in (0, 1].")
  ggplot2::ggplot(data, ggplot2::aes(x = probability)) +
    ggplot2::geom_histogram(binwidth = binwidth, boundary = 0, closed = "right",
                            fill = "steelblue", colour = "white") +
    ggplot2::facet_grid(model ~ observed, drop = FALSE) +
    ggplot2::coord_cartesian(xlim = c(0, 1)) +
    ggplot2::labs(x = paste("Predicted probability of", event), y = "Test cases")
}
