# Compare fixed caret classifiers on an independent held-out sample.
# Each prediction column contains class labels in the same row order as observed.
compare_classifiers <- function(observed, predictions, B = 9999L, seed = 123L,
                                positive = NULL) {
  if (!is.factor(observed)) observed <- factor(observed)
  predictions <- as.data.frame(predictions, stringsAsFactors = FALSE,
                               optional = TRUE)
  n <- length(observed)
  m <- ncol(predictions)
  if (n < 2L || nrow(predictions) != n || m < 2L)
    stop("Supply at least two models, with one prediction per test observation.")
  if (anyNA(observed) || anyNA(predictions))
    stop("Remove missing rows jointly from observed and all predictions.")
  if (length(B) != 1L || !is.numeric(B) || !is.finite(B) ||
      B < 2 || B != floor(B)) stop("B must be a whole number of at least 2.")

  labs <- levels(observed)
  k <- length(labs)
  if (k < 2L) stop("At least two class levels are required.")
  if (is.null(positive) && k == 2L) positive <- labs[1L]
  if (!is.null(positive) &&
      (k != 2L || length(positive) != 1L || !(positive %in% labs)))
    stop("positive must name one of the two outcome classes in a binary task.")

  model_names <- names(predictions)
  if (is.null(model_names)) model_names <- paste0("Model_", seq_len(m))
  if (anyNA(model_names) || any(!nzchar(model_names)) || anyDuplicated(model_names))
    stop("Use unique, nonempty model names.")
  names(predictions) <- model_names
  pred <- lapply(predictions, function(x) {
    if (!is.atomic(x) || !is.null(dim(x)) || !all(as.character(x) %in% labs))
      stop("Each prediction column must contain class labels from levels(observed).")
    factor(as.character(x), levels = labs)
  })
  # Use unordered factors even if the supplied response was ordinal.
  y <- factor(as.character(observed), levels = labs)
  cm <- lapply(pred, function(p)
    caret::confusionMatrix(data = p, reference = y, positive = positive,
                           mode = "everything"))

  by_class <- do.call(rbind, lapply(seq_len(m), function(j) {
    x <- cm[[j]]$byClass
    if (k == 2L) x <- matrix(x, nrow = 1L, dimnames = list(NULL, names(x)))
    data.frame(Model = model_names[j], Class = if (k == 2L) positive else labs,
               x, row.names = NULL, check.names = FALSE)
  }))
  rownames(by_class) <- NULL
  by_class$PPV <- by_class[["Pos Pred Value"]]
  by_class$NPV <- by_class[["Neg Pred Value"]]
  correct <- vapply(pred, function(p) p == y, logical(n))
  accuracy <- colMeans(correct)
  kappa <- vapply(cm, function(x) unname(x$overall["Kappa"]), numeric(1))
  kappa[!is.finite(kappa)] <- NA_real_

  # Resample each test row with all its predictions. Compute unweighted kappa
  # from observed agreement and the two marginal class distributions.
  y_id <- as.integer(y)
  p_id <- lapply(pred, as.integer)
  boot_acc <- boot_kap <- matrix(NA_real_, nrow = B, ncol = m)
  if (!is.null(seed)) set.seed(seed)
  for (r in seq_len(B)) {
    i <- sample.int(n, n, replace = TRUE)
    obs_prop <- tabulate(y_id[i], nbins = k) / n
    acc <- colMeans(correct[i, , drop = FALSE])
    boot_acc[r, ] <- acc
    for (j in seq_len(m)) {
      pred_prop <- tabulate(p_id[[j]][i], nbins = k) / n
      chance <- sum(obs_prop * pred_prop)
      if (chance < 1) boot_kap[r, j] <- (acc[j] - chance) / (1 - chance)
    }
  }
  interval <- function(x, estimate) {
    x <- x[is.finite(x)]
    if (!is.finite(estimate) || length(x) < 0.99 * B)
      return(c(NA_real_, NA_real_))
    unname(stats::quantile(x, c(0.025, 0.975)))
  }
  kap_ci <- vapply(seq_len(m), function(j) interval(boot_kap[, j], kappa[j]),
                   numeric(2))
  overall <- function(field) {
    vapply(cm, function(x) x$overall[[field]], numeric(1))
  }
  performance <- data.frame(
    Model = model_names, N = n, Accuracy = accuracy,
    Accuracy_lower = overall("AccuracyLower"),
    Accuracy_upper = overall("AccuracyUpper"),
    NoInformationRate = overall("AccuracyNull"),
    Accuracy_gt_NIR_p = overall("AccuracyPValue"),
    McNemar_p = overall("McnemarPValue"),
    Kappa = kappa, Kappa_lower = kap_ci[1, ], Kappa_upper = kap_ci[2, ],
    Kappa_B_valid = colSums(is.finite(boot_kap)), row.names = NULL
  )
  if (k == 2L) {
    fields <- c("Class", "Sensitivity", "Specificity", "Precision", "Recall",
                "F1", "PPV", "NPV")
    performance <- cbind(performance, by_class[, fields, drop = FALSE])
    names(performance)[names(performance) == "Class"] <- "Positive_class"
  }
  performance <- performance[order(-accuracy), , drop = FALSE]

  pairs <- combn(seq_len(m), 2L, simplify = FALSE)
  pairwise <- do.call(rbind, lapply(pairs, function(pair) {
    a <- pair[1L]
    b <- pair[2L]
    a_only <- sum(correct[, a] & !correct[, b])
    b_only <- sum(!correct[, a] & correct[, b])
    n_disc <- a_only + b_only
    p_acc <- if (n_disc == 0L) 1 else
      stats::binom.test(a_only, n_disc, p = 0.5)$p.value
    da <- accuracy[a] - accuracy[b]
    dk <- kappa[a] - kappa[b]
    aci <- interval(boot_acc[, a] - boot_acc[, b], da)
    delta <- boot_kap[, a] - boot_kap[, b]
    delta <- delta[is.finite(delta)]
    kci <- interval(delta, dk)
    p_kap <- if (is.finite(kci[1L]) && length(unique(delta)) > 1L)
      (1 + sum(abs(delta - dk) >= abs(dk))) / (1 + length(delta))
    else if (is.finite(kci[1L]) && dk == 0) 1 else NA_real_
    data.frame(Model_A = model_names[a], Model_B = model_names[b],
               A_only_correct = a_only, B_only_correct = b_only,
               Metric = c("Accuracy", "Kappa"), Difference = c(da, dk),
               CI_lower = c(aci[1L], kci[1L]), CI_upper = c(aci[2L], kci[2L]),
               Test = c("Exact McNemar", "Null-centered bootstrap"),
               p_value = c(p_acc, p_kap), B_valid = c(B, length(delta)),
               row.names = NULL)
  }))
  pairwise$p_Holm <- ave(pairwise$p_value, pairwise$Metric, FUN = function(p)
    stats::p.adjust(p, method = "holm", n = length(p)))
  pairwise$Significant <- pairwise$p_Holm < 0.05
  list(performance = performance, by_class = by_class, pairwise = pairwise,
       confusion_matrices = lapply(cm, function(x) x$table),
       confusion_reports = cm)
}
