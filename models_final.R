#=========================================================================
# TB-attributed mortality: classification models
# Follows the structure of Script_1_Clasif.R
#=========================================================================
#setwd("/home/sibile/Desktop/bioinfo/data mining/project")   # folder with the CSV and helper scripts

#-----------------------------------------
# 0. Packages
#-----------------------------------------
packages <- c("tidyverse", "caret", "pROC", "glmnet", "ranger", "xgboost", "PRROC")
missing_pkgs <- packages[!packages %in% rownames(installed.packages())]
if (length(missing_pkgs)) install.packages(missing_pkgs)
invisible(lapply(packages, library, character.only = TRUE))

source("compare_classifiers.R")
source("test_probability_histograms.R")

#-----------------------------------------
# 1. Cleaning (same steps as initial_data_analysis.r)
#-----------------------------------------
data <- read.csv("TubPacientoZalingasIprotis.csv")

clean <- data %>%
  filter(vda_ak_validacija == "Tinkamas") %>%
  mutate(
    ar_mire_nuo_tub   = as.logical(na_if(ar_mire_nuo_tub, "")),
    mirties_nuo_tub_d = na_if(trimws(mirties_nuo_tub_d), "")
  ) %>%
  filter(!(ar_mire_nuo_tub %in% TRUE & is.na(mirties_nuo_tub_d))) %>%
  mutate(ar_mire_nuo_tub = if_else(ar_mire_nuo_tub %in% FALSE &
                                     !is.na(mirties_nuo_tub_d),
                                   TRUE, ar_mire_nuo_tub)) %>%
  group_by(paciento_asmens_kodas) %>%
  filter(n() == 1) %>%
  ungroup() %>%
  mutate(tuberculosis_group = str_extract(toupper(ligos_kodas), "^A1[5-9]"))

nrow(clean)   # expected 45695

#-----------------------------------------
# 2. Modelling data set
#-----------------------------------------
predictors <- c("rukymas_id", "rukymo_stazas_id", "alkoholis_id",
                "tuberculosis_group", "paciento_lytis")

model_df <- clean %>%
  filter(!is.na(ar_mire_nuo_tub)) %>%                 # known outcome only
  # code 0 / NA = not recorded -> treated as missing and dropped
  # (alternative: keep as an "unknown" level)
  filter(rukymas_id != 0, alkoholis_id != 0,
         !is.na(rukymo_stazas_id), !is.na(tuberculosis_group)) %>%
  mutate(
    # Outcome: valid R names, event of interest ("died") first
    outcome = factor(if_else(ar_mire_nuo_tub, "died", "survived"),
                     levels = c("died", "survived")),
    
    rukymas_id   = relevel(factor(rukymas_id), ref = "4"),     # non-smoker
    alkoholis_id = relevel(factor(alkoholis_id), ref = "1"),   # non-user
    
    # <1 year (n = 66) merged with 1-10 years
    rukymo_stazas_id = factor(if_else(rukymo_stazas_id == 1, 2L,
                                      as.integer(rukymo_stazas_id))),
    
    # A17 (n = 55) merged with A19: both rare, both severe disseminated forms of TB
    tuberculosis_group = factor(if_else(tuberculosis_group %in% c("A17", "A19"),
                                        "A17_A19", tuberculosis_group)),
    tuberculosis_group = relevel(tuberculosis_group, ref = "A15"),
    
    # Original codes: M = female, V = male
    paciento_lytis = factor(dplyr::recode(paciento_lytis, M = "F", V = "M"),
                            levels = c("F", "M"))
  ) %>%
  dplyr::select(all_of(predictors), outcome) %>%
  as.data.frame()

dim(model_df)
table(model_df$outcome)
prop.table(table(model_df$outcome))
sapply(model_df[predictors], table)

#-----------------------------------------
# 3. Stratified train / test split
#-----------------------------------------
set.seed(123)
train_ind <- createDataPartition(model_df$outcome, p = 0.75, list = FALSE)
train <- model_df[train_ind, ]
test  <- model_df[-train_ind, ]

# table() counts died vs survived, and prop.table() turns the counts into proportions. 
# This checks that the stratification worked.
prop.table(table(train$outcome))
prop.table(table(test$outcome))

# checks whether almost all patients have the same value.
nearZeroVar(train[predictors], saveMetrics = TRUE)

#-----------------------------------------
# 4. Collinearity (training set only)
#-----------------------------------------
## 4.1 Cramer's V for every pair of predictors
cramers_v <- function(x, y) {
  tab  <- table(x, y)
  chi2 <- suppressWarnings(chisq.test(tab, correct = FALSE)$statistic)
  unname(sqrt(chi2 / (sum(tab) * (min(dim(tab)) - 1))))
}

cv_mat <- outer(predictors, predictors, Vectorize(function(a, b)
  cramers_v(train[[a]], train[[b]])))

dimnames(cv_mat) <- list(predictors, predictors)

round(cv_mat, 2)

## 4.2 GVIF per variable in a logistic regression with all predictors
# GVIF^(1/(2*Df)) below ~2.2 (GVIF below ~5) is usually considered acceptable.
car::vif(glm(reformulate(predictors, response = "outcome"),
             data = train, family = binomial))

# Decision: all 5 predictors are kept in every model.
# Smoking intensity (rukymas_id) and smoking duration (rukymo_stazas_id) are
# moderately associated (Cramer's V = 0.61), mainly because non-smokers coincide
# in both variables. Adjusted GVIF values (1.87 and 2.29) show only moderate
# collinearity, and keeping duration improved cross-validated ROC AUC of the
# logistic regression (0.720 vs 0.713 without it). Collinearity does not harm
# predictions, but it makes the individual smoking coefficients less stable,
# so the smoking odds ratios (section 10) are interpreted with caution.

# Model formula: outcome ~ rukymas_id + rukymo_stazas_id + alkoholis_id + tuberculosis_group + paciento_lytis
f_all <- reformulate(predictors, response = "outcome")
f_all

#-----------------------------------------
# 5. Resampling set-up
#-----------------------------------------
# Same folds for every model -> fair comparison
set.seed(123)
cv_folds <- createMultiFolds(train$outcome, k = 5, times = 3)
# Splits the training data into 5 parts (folds), and repeats this with 3 different random splits, 
# giving 15 train/hold-out combinations. Each combination trains on 4/5 of the data and checks on the remaining 1/5. 
# The folds are stratified by outcome, so each keeps about 14% deaths. 
# Saving the folds in a variable means every model uses exactly the same splits, which makes the comparison fair.

ctrl <- trainControl(method = "repeatedcv", number = 5, repeats = 3,
                     index = cv_folds,
                     classProbs = TRUE,
                     summaryFunction = twoClassSummary,
                     # Calculates ROC AUC, sensitivity and specificity for each fold, instead of the default accuracy and kappa.
                     savePredictions = "final",
                     sampling = "down")       # class imbalance

#-----------------------------------------
# 5.1 Does smoking duration add information? (supports the decision in section 4)
#-----------------------------------------
# Logistic regression with all 5 predictors vs without smoking duration,
# evaluated on the same cross-validation folds (training data only)
f_filtered <- reformulate(setdiff(predictors, "rukymo_stazas_id"), response = "outcome")

set.seed(123)
lrFilteredFit <- train(f_filtered, data = train, method = "glm", family = binomial,
                       metric = "ROC", trControl = ctrl)
# The model with all predictors is the baseline LR (lrFit, section 6.1),
# so the comparison is run after it is fitted (end of section 6.1).

#-----------------------------------------
# 6. Models
#-----------------------------------------
## 6.1 Logistic regression (baseline)
set.seed(123)

lrFit <- train(f_all, data = train, method = "glm", family = binomial,
               metric = "ROC", trControl = ctrl)
lrFit

# Section 5.1 check: LR without smoking duration vs LR with all predictors
# Mean cross-validated ROC AUC (earlier run: 0.713 without duration, 0.720 with it)
c(LR_without_duration = lrFilteredFit$results$ROC,
  LR_all_predictors   = lrFit$results$ROC)

# Paired comparison across the 15 folds
dur_resamps <- resamples(list(without_duration = lrFilteredFit,
                              all_predictors   = lrFit))
summary(diff(dur_resamps, metric = "ROC"))

## 6.2 Logistic regression with interactions
f_int <- update(f_all, . ~ . + alkoholis_id:paciento_lytis +
                  rukymas_id:alkoholis_id)
set.seed(123)
lrIntFit <- train(f_int, data = train, method = "glm", family = binomial,
                  metric = "ROC", trControl = ctrl)
lrIntFit

## 6.3 Penalized logistic regression
glmnGrid <- expand.grid(alpha  = c(0, 0.25, 0.5, 0.75, 1),
                        lambda = 10^seq(-4, -1, length = 20))
set.seed(123)
glmnFit <- train(f_all, data = train, method = "glmnet",
                 tuneGrid = glmnGrid, metric = "ROC", trControl = ctrl)
glmnFit
#plot(glmnFit, plotType = "level")
plot(glmnFit)

## 6.4 Random forest
rfGrid <- expand.grid(mtry = c(2, 3, 5, 8),
                      splitrule = "gini",
                      min.node.size = c(10, 50, 100))
# mtry: how many predictor columns each split can choose from, picked at random. 
# The formula turns your 5 predictors into 14 dummy columns. 
# The usual default is about √14 ≈ 4, so 2–8 covers it on both sides. 
# A small mtry gives more varied trees; a large mtry makes the trees more similar to each other.
set.seed(123)
rfFit <- train(f_all, data = train, method = "ranger",
               num.trees = 500, importance = "impurity",
               tuneGrid = rfGrid, metric = "ROC", trControl = ctrl)
# num.trees = 500: the forest averages 500 trees. 
# More trees give more stable predictions; beyond a few hundred, little changes.
rfFit

## 6.5 Gradient boosting (XGBoost)
xgbGrid <- expand.grid(nrounds = c(100, 300),
                       max_depth = c(2, 3, 4),
                       eta = c(0.05, 0.1),
                       gamma = 0,
                       colsample_bytree = 0.8,
                       min_child_weight = 1,
                       subsample = 0.8)
set.seed(123)
xgbFit <- train(f_all, data = train, method = "xgbTree",
                tuneGrid = xgbGrid, metric = "ROC", trControl = ctrl,
                verbosity = 0)
xgbFit

models <- list(
  LR         = lrFit,
  LR_int     = lrIntFit,
  LR_penal   = glmnFit,
  RF         = rfFit,
  XGB        = xgbFit
)

#-----------------------------------------
# 7. Cross-validated comparison (training data only)
#-----------------------------------------
# All models used the same folds, so their fold results can be compared pairwise
resamps <- resamples(models[c("LR", "LR_int", "LR_penal", "RF", "XGB")])
summary(resamps)
bwplot(resamps, metric = "ROC")
summary(diff(resamps, metric = "ROC"))

#-----------------------------------------
# 8. Decision thresholds from out-of-fold predictions (NOT the test set)
#-----------------------------------------
best_threshold <- function(fit, method = "youden") {
  oof <- fit$pred
  r <- pROC::roc(oof$obs, oof$died, levels = c("survived", "died"),
                 direction = "<", quiet = TRUE)
  pROC::coords(r, "best", best.method = method, ret = "threshold")$threshold[1]
}

thresholds <- vapply(models, best_threshold, numeric(1))
thresholds

#-----------------------------------------
# 9. Final evaluation on the test set (used once)
#-----------------------------------------
test_x   <- test[, predictors]
observed <- test$outcome

prob_died <- as.data.frame(lapply(models, function(m)
  predict(m, newdata = test_x, type = "prob")[, "died"]))

pred_class <- as.data.frame(Map(function(p, thr)
  factor(if_else(p >= thr, "died", "survived"), levels = levels(observed)),
  prob_died, thresholds[names(prob_died)]), check.names = FALSE)

## 9.1 Threshold-based metrics + pairwise tests
results <- compare_classifiers(observed, pred_class, B = 2000, seed = 123,
                               positive = "died")
print(results$performance, digits = 3)
print(subset(results$pairwise, Significant %in% TRUE), digits = 3)
results$confusion_matrices

## 9.2 Probability histograms
dt <- test_class_predictions(models, test_x, observed, event = "died")
plot_test_probabilities(dt)

## 9.3 ROC curves + AUC with DeLong CI
roc_curves <- lapply(prob_died, function(p)
  pROC::roc(observed, p, levels = c("survived", "died"),
            direction = "<", quiet = TRUE))

aucs <- vapply(roc_curves, function(r) as.numeric(pROC::auc(r)), numeric(1))
legend_labels <- setNames(sprintf("%s (AUC %.3f)", names(aucs), aucs), names(aucs))

pROC::ggroc(roc_curves, legacy.axes = TRUE, linewidth = 0.9) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey65") +
  scale_colour_discrete(labels = legend_labels) +
  coord_equal() +
  labs(title = "Test-set ROC curves",
       x = "False positive rate (1 - specificity)",
       y = "True positive rate (sensitivity)",
       colour = "Model") +
  theme_minimal()

## 9.4 Precision-recall AUC
pr_aucs <- vapply(prob_died, function(p)
  PRROC::pr.curve(scores.class0 = p[observed == "died"],
                  scores.class1 = p[observed == "survived"])$auc.integral,
  numeric(1))

auc_table <- do.call(rbind, lapply(names(roc_curves), function(m) {
  ci <- as.numeric(pROC::ci.auc(roc_curves[[m]], method = "delong"))
  data.frame(Model = m, ROC_AUC = ci[2], CI_lower = ci[1], CI_upper = ci[3],
             PR_AUC = pr_aucs[[m]], Threshold = thresholds[[m]])
}))
auc_table <- auc_table[order(auc_table$ROC_AUC, decreasing = TRUE), ]
print(auc_table, row.names = FALSE, digits = 3)
# PR-AUC of a random classifier = prevalence
mean(observed == "died")

## 9.5 Is the best model significantly better than the LR baseline?
best <- auc_table$Model[1]
if (best != "LR") pROC::roc.test(roc_curves[[best]], roc_curves[["LR"]],
                                 method = "delong")

#-----------------------------------------
# 10. Variable importance
#-----------------------------------------
## Odds ratios from the baseline LR
# Refitted on the full training set without down-sampling: lrFit$finalModel was
# fitted on down-sampled data (about 8,000 patients), which gives wider CIs.
lr_glm <- glm(f_all, data = train, family = binomial)
# glm models "survived" vs "died" (second factor level = 1),
# so flip the sign to get odds ratios for death.
# Smoking intensity and duration are collinear (section 4): each smoking OR is
# the effect of one variable with the other held fixed, so interpret with caution.
or_table <- data.frame(
  OR       = exp(-coef(lr_glm)),
  CI_lower = exp(-confint.default(lr_glm)[, 2]),
  CI_upper = exp(-confint.default(lr_glm)[, 1])
)
round(or_table, 3)

## Model-based importance
imp <- lapply(models[c("LR", "LR_penal", "RF", "XGB")], varImp)
imp
plot(imp$XGB, top = 14)
plot(imp$RF,  top = 14)

#-----------------------------------------
# 11. Save
#-----------------------------------------

write.csv(results$performance, "test_performance.csv", row.names = FALSE)
write.csv(auc_table, "test_auc.csv", row.names = FALSE)