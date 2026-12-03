#-----------------------------------------
# Packages
#-----------------------------------------
library(AppliedPredictiveModeling)
library(caret)
library(MASS)
library(pROC)
library(randomForest)
library(glmnet)
library(pamr)
library(pls)
library(rms)
library(sparseLDA)
library(subselect)
library(C50)
library(gbm)
library(rpart)
library(ipred)
library(partykit)
library(RWeka)
library(earth)
library(kernlab)
library(mda)
library(nnet)
library(rrcov)
library(xgboost)
library(e1071)
library(lightgbm)
#install.packages('mlbench')
library(mlbench)

#-----------------------------------------
# Example artificial data
#-----------------------------------------

true.class <- as.factor(c("neg", "pos", "neg", "neg", "neg", "neg", "pos", "pos",
                          "neg", "pos", "neg", "neg", "neg", "pos", "neg", "pos",
                          "pos", "pos", "pos", "neg", "pos", "neg", "neg", "neg",
                          "neg", "neg", "pos", "neg", "neg", "neg", "neg", "neg",
                          "neg", "neg", "pos", "neg", "neg", "pos", "neg"))
pred.prob.model1 <- c(0.023, 0.169, 0.923, 0.015, 0.217, 0.047, 0.403, 0.238,
                      0.111, 0.881, 0.363, 0.054, 0.078, 0.226, 0.167, 0.478,
                      0.927, 0.946, 0.992, 0.022, 0.112, 0.039, 0.386, 0.072,
                      0.269, 0.066, 0.936, 0.223, 0.246, 0.006, 0.031, 0.110,
                      0.058, 0.133, 0.286, 0.180, 0.103, 0.741, 0.141)
pred.prob.model2 <- c(0.011, 0.320, 0.888, 0.012, 0.620, 0.015, 0.737, 0.036,
                      0.288, 0.768, 0.206, 0.252, 0.084, 0.354, 0.360, 0.384,
                      0.874, 0.806, 0.825, 0.010, 0.126, 0.015, 0.338, 0.054,
                      0.433, 0.100, 0.591, 0.582, 0.272, 0.022, 0.007, 0.182,
                      0.021, 0.246, 0.442, 0.363, 0.096, 0.764, 0.133)
pred.class.model1 <- as.factor(c("neg", "neg", "pos", "neg", "neg", "neg", "neg",
                                 "neg", "neg", "pos", "neg", "neg", "neg", "neg",
                                 "neg", "neg", "pos", "pos", "pos", "neg", "neg",
                                 "neg", "neg", "neg", "neg", "neg", "pos", "neg",
                                 "neg", "neg", "neg", "neg", "neg", "neg", "neg",
                                 "neg", "neg", "pos", "neg"))
pred.class.model2 <- as.factor(c("neg", "neg", "pos", "neg", "pos", "neg", "pos",
                                 "neg", "neg", "pos", "neg", "neg", "neg", "neg",
                                 "neg", "neg", "pos", "pos", "pos", "neg", "neg",
                                 "neg", "neg", "neg", "neg", "neg", "pos", "pos",
                                 "neg", "neg", "neg", "neg", "neg", "neg", "neg",
                                 "neg", "neg", "pos", "neg"))

####### Sensitivity and Specificity
# caret has functions for computing sensitivity and specificity. These functions
# require the user to indicate the role of each of the classes:
# Class 1 will be used as the event of interest
sensitivity(data = pred.class.model1,
            reference = true.class,
            positive = "pos")
specificity(data = pred.class.model1,
            reference = true.class,
            negative = "neg")
# Predictive values can also be computed either by using the prevalence
posPredValue(data = pred.class.model1,
             reference = true.class,
             positive = "pos")
negPredValue(data = pred.class.model1,
             reference = true.class,
             negative = "neg")
# Change the prevalence manually
posPredValue(data = pred.class.model1,
             reference = true.class,
             positive = "pos",
             prevalence = .35)

######## Confusion Matrix
# There are several functions in R to create the confusion matrix. The
# confusionMatrix function in the caret package produces the table and associated
# statistics:
confusionMatrix(data = pred.class.model1,
                reference = true.class,
                positive = "pos")

####### ROC curves
# The pROC package (Robin et al. 2011) can create the curve and derive various
# statistics.
rocCurve <- roc(response = true.class,
                predictor = pred.prob.model1,
                levels = levels(true.class))
auc(rocCurve)
ci(rocCurve)
plot(rocCurve)

rocCurve <- roc(true.class ~ pred.prob.model1 + pred.prob.model2 ,
                levels = levels(true.class))
auc(rocCurve$pred.prob.model1)
auc(rocCurve$pred.prob.model2)
ci(rocCurve$pred.prob.model1)
ci(rocCurve$pred.prob.model2)
plot(rocCurve$pred.prob.model1, legacy.axes = TRUE)
lines(rocCurve$pred.prob.model1, col=2, lty = 3)

## By default, the x-axis goes backwards, used
## the option legacy.axes = TRUE to get 1-spec
## on the x-axis moving from 0 to 1
## Also, another curve can be added using
## add = TRUE the next time plot.auc is used.
dt <- data.frame(diabetes = true.class, pred1 = pred.prob.model1,
                 class1 = pred.class.model1, pred2 = pred.prob.model2,
                 class2 = pred.class.model2)
ggplot(dt, aes(x = pred1)) +
  geom_histogram(binwidth = .05) +
  facet_wrap(~diabetes) +
  xlab("Probability of Class #1")

ggplot(dt, aes(x = pred2)) +
  geom_histogram(binwidth = .05) +
  facet_wrap(~diabetes) +
  xlab("Probability of Class #1")

#-----------------------------------------
# Data
#-----------------------------------------



data(SynthDiabetes, package="mlbench")
db <- SynthDiabetes[complete.cases(SynthDiabetes),]
head(db)
str(db)

db$diabetes <- factor(db$diabetes, levels = c("pos", "neg"), ordered = TRUE)
nearZeroVar(db)

# Training and test sets:
## 75% of the sample size
smp_size <- floor(0.75 * nrow(db))
## set the seed to make your partition reproductible
set.seed(123)
train_ind <- sample(seq_len(nrow(db)), size = smp_size)
train <- db[train_ind, ]
test <- db[-train_ind, ]

# How can extreme collinearity problems (such as linear combinations) be diagnosed?
# The trim.matrix function in subselect takes a square, symmetric
# matrix (such as the covariance matrix) and uses an algorithm to eliminate
# linear combinations. For example, the train set has no such issues:
CovMat <- cov(train[,-9])
trimmingResults <- trim.matrix(CovMat)
## See if any predictors were eliminated:
trimmingResults$names.discarded

############ Linear models
set.seed(123)
ctrl <- trainControl(method = "LGOCV",
                     summaryFunction = twoClassSummary,
                     classProbs = TRUE,
                     savePredictions = TRUE)

# Logistic regression
lrFull <- train(train[,-9],
                y = train$diabetes,
                method = "glm",
                metric = "ROC",
                trControl = ctrl)
lrFull
summary(lrFull)

confusionMatrix(data = predict(lrFull, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

lrReduced <- train(diabetes ~ glucose + mass + age + I(age^2),
                   data = train,
                   method = "glm",
                   metric = "ROC",
                   trControl = ctrl)
lrReduced
summary(lrReduced)

head(lrReduced$pred)

confusionMatrix(data = predict(lrReduced, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

# Linear Discriminant Analysis

set.seed(123)
ldaFit <- train(x = train[,-9], y = train$diabetes,
                method = "lda",
                preProc = c("center","scale"),
                metric = "ROC",
                trControl = ctrl)
ldaFit
ldaFit$finalModel


confusionMatrix(data = predict(ldaFit, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

# PLS
set.seed(123)
plsFit2 <- train(x = train[,-9], y = train$diabetes,
                 method = "pls",
                 tuneGrid = expand.grid(.ncomp = 1:3),
                 preProc = c("center","scale"),
                 metric = "ROC",
                 trControl = ctrl)
plsFit2
plot(plsFit2)
plot(plsFit2$finalModel)
plsImpD <- varImp(plsFit2, scale = FALSE)
plsImpD
plot(plsImpD, top = 5, scales = list(y = list(cex = .95)))

confusionMatrix(data = predict(plsFit2, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")


# Penalized Models
glmnGrid <- expand.grid(.alpha = c(0, .1, .2, .4),
                        .lambda = seq(.01, .2, length = 20))
set.seed(123)
glmnTuned <- train(train[,-9], y = train$diabetes,
                   method = "glmnet",
                   tuneGrid = glmnGrid,
                   preProc = c("center", "scale"),
                   metric = "ROC",
                   trControl = ctrl)
glmnTuned
plot(glmnTuned, plotType = "level")
confusionMatrix(data = predict(glmnTuned, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")


############ Nonlienar models
# QDA
set.seed(123)
# qda do not have any tuning parameters
qdaFit <- train(train[,-9], train$diabetes,
                method = "qda",
                metric = "ROC",
                trControl = ctrl)
qdaFit

qdaFit$finalModel
predict(qdaFit, newdata = head(test))

confusionMatrix(data = predict(qdaFit, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

# RDA
tunegrid <- expand.grid(.lambda=c(0, 0.01, 0.1, 0.5, 1),
                        .gamma=c(0, 0.01, 0.1, 0.2, 0.5, 1))
rdaFit <- train(train[,-9], train$diabetes,
                method = "rda",
                tuneGrid = tunegrid,
                metric = "ROC",
                trControl = ctrl)
rdaFit
rdaFit$finalModel
confusionMatrix(data = predict(rdaFit, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

# Neural Networks
nnetGrid <- expand.grid(.size = 1:5,
                        .decay = c(0, .1, 1, 2))
maxSize <- max(nnetGrid$.size)
set.seed(123)
nnetFit <- train(diabetes ~ .,
                 data = train,
                 method = "nnet",
                 metric = "ROC",
                 preProc = c("center", "scale", "spatialSign"),
                 tuneGrid = nnetGrid,
                 trace = FALSE,
                 maxit = 2000,
                 trControl = ctrl)
nnetFit
plot(nnetFit)
nnetFit$finalModel

confusionMatrix(data = predict(nnetFit, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")

# Support Vector Machines
class.weights = c(neg = 2, pos = 1)
set.seed(123)
sigmaRangeReduced <- sigest(as.matrix(train[,-9]))
svmRGridReduced <- expand.grid(.sigma = sigmaRangeReduced[1],
                               .C = 2^(seq(-4, 4)))
svmRModel <- train(train[,-9], train$diabetes,
                   method = "svmRadial",
                   metric = "ROC",
                   preProc = c("center", "scale"),
                   tuneGrid = svmRGridReduced,
                   fit = FALSE,
                   trControl = ctrl)
svmRModel
plot(svmRModel)

confusionMatrix(data = predict(svmRModel, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")


# K-Nearest Neighbors
set.seed(123)
ctrl <- trainControl(method="repeatedcv",repeats = 3,
                     classProbs=TRUE,summaryFunction = twoClassSummary)
knnFit <- train(diabetes ~ ., data=train,
                method = "knn",
                metric = "ROC",
                preProc = c("center", "scale"),
                tuneLength = 20,
                trControl = ctrl)
knnFit

confusionMatrix(data = predict(knnFit, newdata = test[,-9]),
                reference = test$diabetes,
                positive = "pos")


#-----------------------------------------
# Comparing models
#-----------------------------------------

source("compare_classifiers.R")

models <- list(
  logistic_full   = lrFull,
  logistic_red    = lrReduced,
  LDA             = ldaFit,
  PLS             = plsFit2,
  logistic_pen    = glmnTuned,
  QDA             = qdaFit,
  RDA             = rdaFit,
  NN              = nnetFit,
  SVM             = svmRModel,
  KNN             = knnFit
)

observed <- test[,9]

# observed must contain the true class labels in the same row order as testC
predictions <- as.data.frame(
  lapply(models, predict, newdata = test[,-9], type = "raw"),
  check.names = FALSE
)

results <- compare_classifiers(observed, predictions, B = 9999, seed = 123)

# For a binary outcome, you can explicitly select the event class
# results <- compare_classifiers(observed, predictions, positive = "yes")

print(results$performance, digits = 4)
print(results$by_class, digits = 4)
print(results$pairwise, digits = 4)

subset(results$pairwise, Significant %in% TRUE)
results$confusion_matrices[["SVM"]]

#-----------------------------------------
# Checking classes
#-----------------------------------------


library(ggplot2)
source("test_probability_histograms.R")

# Check the exact class labels used during training
models[[1]]$levels

# Replace "yes" with the label that means diabetes in your data.
# observed must contain the true classes in the same row order as testC.
dt <- test_class_predictions(models, test[,-9], observed, event = "pos")

# Compare all models on shared axes
plot_test_probabilities(dt)

# Or reproduce your two separate plots
plot_test_probabilities(dt, model = names(models)[1])
plot_test_probabilities(dt, model = names(models)[2])

#-----------------------------------------
# ROC curves
#-----------------------------------------

# pROC expects the negative class first and the positive class second.
event <- "pos"
negative <- setdiff(levels(dt$observed), event)
stopifnot(length(negative) == 1L, all(dt$event == event),
          all(table(dt$observed) > 0))

roc_curves <- lapply(split(dt, dt$model), function(d) {
  pROC::roc(
    response  = d$observed,
    predictor = d$probability,
    levels    = c(negative, event),
    direction = "<",   # Higher probabilities indicate the positive class
    quiet     = TRUE
  )
})

# Label each curve with the model name and its test-set AUC.
aucs <- vapply(roc_curves, function(r) as.numeric(pROC::auc(r)), numeric(1))
legend_labels <- setNames(
  sprintf("%s (AUC %.3f)", names(aucs), aucs),
  names(aucs)
)

pROC::ggroc(roc_curves, legacy.axes = TRUE, linewidth = 0.9) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey65") +
  scale_colour_discrete(labels = legend_labels) +
  coord_equal() +
  labs(
    title = "Test-set ROC curves",
    x = "False positive rate (1 − specificity)",
    y = "True positive rate (sensitivity)",
    colour = "Model"
  ) +
  theme_minimal()


auc_table <- do.call(rbind, lapply(names(roc_curves), function(model) {
  r <- roc_curves[[model]]
  ci <- as.numeric(pROC::ci.auc(r, conf.level = 0.95, method = "delong"))
  
  data.frame(
    Model    = model,
    AUC      = as.numeric(pROC::auc(r)),
    CI_lower = ci[1],
    CI_upper = ci[3]
  )
}))

auc_table <- auc_table[order(auc_table$AUC, decreasing = TRUE), ]
print(auc_table, row.names = FALSE, digits = 4)

#-----------------------------------------
# Discriminant analysis graphs
#-----------------------------------------

source("plot_class_separation.R")

# Use the same predictors supplied to train()
X <- train[, -9, drop = FALSE]
fits <- list(LDA = ldaFit, QDA = qdaFit, RDA = rdaFit)

# Choose two numeric predictors from names(X).
p <- plot_class_separation(
  models     = fits,
  predictors = X,
  observed   = train$diabetes,
  x          = "glucose",
  y          = "mass"
)

print(p)
ggsave("diabetes_class_separation.png", p, width = 11, height = 4.5, dpi = 300)


#-----------------------------------------
# Full models graphs
#-----------------------------------------

p_all <- plot_class_separation(
  models     = models,
  predictors = X,
  observed   = train$diabetes,
  x          = "glucose",
  y          = "mass"
) +
  ggplot2::facet_wrap(~ model, ncol = 3) +
  ggplot2::labs(title = "Diabetes classification regions by model")

print(p_all)

ggplot2::ggsave(
  "diabetes_all_models.png", plot = p_all,
  width = 12, height = 3 * ceiling(length(models) / 3) + 1,
  dpi = 300
)