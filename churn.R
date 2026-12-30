# Bank customer churn | Rylee Hegedus & Aditya Tutika
# Adapted from the code displayed in the Phase 2 report.
library(tidyverse)
library(tidymodels)
library(vip)

if (!file.exists("Churn_Modelling.csv")) {
  stop("Place Churn_Modelling.csv in the project directory before running this script.")
}

# Prepare customer features and the stratified split ----
churn = read_csv("Churn_Modelling.csv")

churn = churn %>% dplyr::select(-RowNumber,-CustomerId,-Surname)

churn = churn %>% mutate(Geography=as_factor(Geography))

churn= churn %>% mutate(Gender=as_factor(Gender))

churn= churn %>% mutate(HasCrCard=as_factor(HasCrCard))

churn= churn %>% mutate(IsActiveMember=as_factor(IsActiveMember))

churn= churn %>% mutate(Exited=as_factor(Exited))

churn = churn %>% mutate(HasCrCard = fct_recode(HasCrCard,"No" = "0", "Yes" = "1" ))

churn = churn %>% mutate(IsActiveMember = fct_recode(IsActiveMember,"No" = "0", "Yes" = "1" ))

churn = churn %>% mutate(Exited = fct_recode(Exited,"No" = "0", "Yes" = "1" ))

library(skimr)
skim(churn)

churn= churn %>% filter(Age < 70)

set.seed(1234)
churn_split = initial_split(churn, prop = 0.7, strata=Exited)
train = training(churn_split)
test = testing(churn_split)

table(train$Exited)

mean(train$Exited == "No")

# Logistic regression and feature selection ----
logreg_model =
  logistic_reg() %>%
  set_engine("glm")

logreg_recipe = recipe(Exited ~ CreditScore + Geography + Gender + Age + Tenure + Balance + NumOfProducts + HasCrCard + IsActiveMember + EstimatedSalary, data = train)


logreg_wf = workflow() %>%
  add_recipe(logreg_recipe) %>%
  add_model(logreg_model)

logreg_fit = fit(logreg_wf,train)

logreg_output = tidy(logreg_fit)
logreg_output = logreg_output %>% dplyr::select(term, estimate, p.value)
logreg_output

logreg_model2 =
  logistic_reg() %>%
  set_engine("glm")

logreg_recipe2 = recipe(Exited ~ Geography + Age + Gender + Balance + NumOfProducts+ IsActiveMember, data = train)

logreg_wf2 = workflow() %>%
  add_recipe(logreg_recipe2) %>%
  add_model(logreg_model2)

logreg_fit2 = fit(logreg_wf2,train)

tidy(logreg_fit2)

glance(logreg_fit2)

# Training ROC curve and reported cutoff ----
predicttrain = predict(logreg_fit2, train, type="prob")

predicttrain = predicttrain[".pred_Yes"]

ROCRpred = ROCR::prediction(predicttrain[[1]], train$Exited, label.ordering = c("No", "Yes"))

ROCRperf = ROCR::performance(ROCRpred, "tpr", "fpr")
plot(ROCRperf, colorize=TRUE, print.cutoffs.at=seq(0,1,by=0.1), text.adj=c(-0.2,1.7))

opt.cut = function(perf, pred){
    cut.ind = mapply(FUN=function(x, y, p){
        d = (x - 0)^2 + (y-1)^2
        ind = which.min(d)
        c(sensitivity = y[[ind]], specificity = 1-x[[ind]],
            cutoff = p[[ind]])
    }, perf@x.values, perf@y.values, pred@cutoffs)
}
print(opt.cut(ROCRperf, ROCRpred))

t1 = table(train$Exited, predicttrain > 0.2157727)
t1

(t1[1,1]+t1[2,2])/nrow(train)

predictions_test = predict(logreg_fit2, test, type="prob")
predictions_test = predict(logreg_fit2, test, type="prob")[".pred_Yes"]

t2 = table(test$Exited, predictions_test > 0.2157727 )
t2

(t2[1,1]+t2[2,2])/nrow(test)

(t1[2,2]/(t1[2,1]+t1[2,2]))

(t2[2,2]/(t2[2,1]+t2[2,2]))

set.seed(234)
folds = vfold_cv(train, v = 5)

churn_recipe = recipe(Exited ~., train) %>%
  step_dummy(all_nominal(),-all_outcomes())

tree_model = decision_tree(cost_complexity = tune()) %>%
  set_engine("rpart", model = TRUE) %>%
  set_mode("classification")

# Broad tree search ----
tree_grid = grid_regular(cost_complexity(),
                          levels = 25)

churn_wflow =
  workflow() %>%
  add_model(tree_model) %>%
  add_recipe(churn_recipe)

tree_res =
  churn_wflow %>%
  tune_grid(
    resamples = folds,
    grid = tree_grid
    )

tree_res

tree_res %>%
  collect_metrics() %>%
  ggplot(aes(cost_complexity, mean)) +
  geom_line(linewidth = 1.5, alpha = 0.6) +
  geom_point(size = 2) +
  facet_wrap(~ .metric, scales = "free", nrow = 2)

best_tree = tree_res %>%
  select_best(metric ="roc_auc")

best_tree

churn_wf =
  churn_wflow %>%
  finalize_workflow(best_tree)

final_fit = fit(churn_wf, train)

tree = final_fit %>%
  extract_fit_parsnip() %>%
  pluck("fit")

rattle::fancyRpartPlot(tree, tweak = 1.5)

treepred = predict(final_fit, train, type = "class")
head(treepred)

caret::confusionMatrix(treepred$.pred_class, train$Exited, positive="Yes")

treepred_test = predict(final_fit, test, type = "class")

caret::confusionMatrix(treepred_test$.pred_class, test$Exited, positive="Yes")

set.seed(234)
folds = vfold_cv(train, v = 5)

# Guided tree search ----
train_recipe = recipe(Exited ~. , train)

tree_model = decision_tree(cost_complexity = tune()) %>%
  set_engine("rpart", model = TRUE) %>%
  set_mode("classification")

tree_grid = expand.grid(cost_complexity = seq(0.001,0.01,by=0.0001))

train_wflow =
  workflow() %>%
  add_model(tree_model) %>%
  add_recipe(train_recipe)

tree_res =
  train_wflow%>%
  tune_grid(
    resamples = folds,
    grid = tree_grid
    )

tree_res

tree_res %>%
  collect_metrics() %>%
  ggplot(aes(cost_complexity, mean)) +
  geom_line(linewidth = 1.5, alpha = 0.6) +
  geom_point(size = 2) +
  facet_wrap(~ .metric, scales = "free", nrow = 2)

best_tree = tree_res %>%
  select_best(metric="roc_auc")

best_tree

final_wf =
  train_wflow %>%
  finalize_workflow(best_tree)

final_fit = fit(final_wf, train)

tree = final_fit %>%
  extract_fit_parsnip() %>%
  pluck("fit")

rattle::fancyRpartPlot(tree)

treepred = predict(final_fit, train, type = "class")

caret::confusionMatrix(treepred$.pred_class, train$Exited , positive = "Yes")

treetest = predict(final_fit, test, type = "class")

caret::confusionMatrix(treetest$.pred_class, test$Exited, positive = "Yes")

set.seed(123)
rf_folds = vfold_cv(train, v = 5)

churn_recipe = recipe(Exited ~., train) %>%
  step_dummy(all_nominal(), -all_outcomes())

# Default random forest ----
rf_model = rand_forest() %>%
  set_engine("ranger", importance = "permutation") %>%
  set_mode("classification")

churn_wflow =
  workflow() %>%
  add_model(rf_model) %>%
  add_recipe(churn_recipe)

set.seed(123)
churn_fit = fit(churn_wflow, train)

churn_fit

churn_fit %>%
  extract_fit_parsnip() %>%
  vip()

predRFtrain = predict(churn_fit, train)
caret::confusionMatrix(predRFtrain$.pred_class, train$Exited, positive = "Yes")

predRFtest = predict(churn_fit, test)
caret::confusionMatrix(predRFtest$.pred_class, test$Exited, positive = "Yes")

set.seed(123)
rf_folds = vfold_cv(train, v = 5)

churn_recipe = recipe(Exited ~., train) %>%
  step_dummy(all_nominal(), -all_outcomes())

# Tune mtry and minimum node size ----
rf_model = rand_forest(mtry = tune(), min_n = tune(), trees = 500) %>%

  set_engine("ranger", importance = "permutation") %>%
  set_mode("classification")




churn_wflow =
  workflow() %>%
  add_model(rf_model) %>%
  add_recipe(churn_recipe)

set.seed(123)
rf_res = tune_grid(
  churn_wflow,
  resamples = rf_folds,
  grid = 50
)

rf_res %>%
  collect_metrics() %>%
  filter(.metric == "roc_auc") %>%
  dplyr::select(mean, min_n, mtry) %>%
  pivot_longer(min_n:mtry,
    values_to = "value",
    names_to = "parameter"
  ) %>%
  ggplot(aes(value, mean, color = parameter)) +
  geom_point(show.legend = FALSE) +
  facet_wrap(~parameter, scales = "free_x") +
  labs(x = NULL, y = "ROC AUC")

best_rf = select_best(rf_res, metric= "roc_auc")

final_rf = finalize_workflow(
  churn_wflow,
  best_rf
)

final_rf

final_rf_fit = fit(final_rf, train)

final_rf_fit %>% extract_fit_parsnip() %>% vip()

trainpredrf = predict(final_rf_fit, train)
caret::confusionMatrix(trainpredrf$.pred_class, train$Exited,
                positive = "Yes")

testpredrf = predict(final_rf_fit, test)
caret::confusionMatrix(testpredrf$.pred_class, test$Exited,
                positive = "Yes")

# Depth-limited forest ----
churn_recipe2 = recipe(Exited ~., train) %>%
  step_dummy(all_nominal(), -all_outcomes())

rf_model2 = rand_forest(mtry = 3, min_n = 37, trees = 500) %>%

  set_engine("ranger", importance = "permutation", max.depth = 4) %>%

  set_mode("classification")

rf_wflow2 =
  workflow() %>%
  add_model(rf_model2) %>%
  add_recipe(churn_recipe2)

set.seed(123)
churn_fit2 = fit(rf_wflow2, train)

trainpredrf = predict(churn_fit2, train)
caret::confusionMatrix(trainpredrf$.pred_class, train$Exited,
                positive = "Yes")

testpredrf = predict(churn_fit2, test)
caret::confusionMatrix(testpredrf$.pred_class, test$Exited,
                positive = "Yes")
