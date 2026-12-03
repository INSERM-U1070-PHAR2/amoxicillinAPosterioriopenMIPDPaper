library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)
library(purrr)
library(tidyverse)
library(here)
library(stringr)


here::i_am("amoxicillinaposterioripaper/Cross_validation/Graphiques.R")

carlier_1 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Carlier/param_distribution_1.csv")) %>%
   dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
fournier_1 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Fournier/param_distribution_1.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
mellon_1 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Mellon/param_distribution_1.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
rambaud_1 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Rambaud/param_distribution_1.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))

param_distribution_all <- rbind(carlier_1, fournier_1, mellon_1, rambaud_1)

carlier_2 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Carlier/param_distribution_2.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
fournier_2 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Fournier/param_distribution_2.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
mellon_2 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Mellon/param_distribution_2.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
rambaud_2 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Rambaud/param_distribution_2.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))

param_distribution_all_2 <- rbind(carlier_2, fournier_2, mellon_2, rambaud_2)

carlier_3 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Carlier/param_distribution_3.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
fournier_3 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Fournier/param_distribution_3.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
mellon_3 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Mellon/param_distribution_3.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
rambaud_3 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Rambaud/param_distribution_3.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))

param_distribution_all_3 <- rbind(carlier_3, fournier_3, mellon_3, rambaud_3)

carlier_10 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Carlier/param_distribution_10.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
fournier_10 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Fournier/param_distribution_10.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
mellon_10 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Mellon/param_distribution_10.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))
rambaud_10 <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Rambaud/param_distribution_10.csv")) %>%
  dplyr::select(-matches("Carlier|Fournier|Mellon|Rambaud"))

param_distribution_all_10 <- rbind(carlier_10, fournier_10, mellon_10, rambaud_10)

method_order <- c(
  "Averaging",
  "XGBoost",
  "RF",
  "NN",
  "LSTM",
  "SMINN")


prepare_ratio_data <- function(data, prefix) {
  
  true_col <- paste0(prefix, "_True")
  
  # Remove LLOQ for CMIN
  if (prefix == "CMIN") {
    data <- data %>%
      filter(.data[[true_col]] >= 0.5)
  }
  
  if (prefix == "Q"|prefix == "Vp") {
    data <- data %>%
      filter(.data$MODEL_COHORT != "RAMBAUD")
  }
  
  data %>%
    dplyr::select(-matches("(Carlier|Fournier|Mellon|Rambaud|NN_ODE)$")) %>%
    dplyr::select(ID, CRCL_cat, MODEL_COHORT, all_of(true_col), starts_with(paste0(prefix, "_"))) %>%
    pivot_longer(
      cols = -c(ID, CRCL_cat, MODEL_COHORT, all_of(true_col)),
      names_to = "variable",
      values_to = "value"
    ) %>%
    mutate(
      method = str_remove(variable, paste0(prefix, "_")),
      ratio  = value / .data[[true_col]],
      method = factor(method, levels = method_order))
}


auc_data  <- prepare_ratio_data(param_distribution_all, "AUC")
cmin_data <- prepare_ratio_data(param_distribution_all, "CMIN")
cmax_data <- prepare_ratio_data(param_distribution_all, "Cmax")

auc_data_2  <- prepare_ratio_data(param_distribution_all_2, "AUC")
cmin_data_2 <- prepare_ratio_data(param_distribution_all_2, "CMIN")
cmax_data_2 <- prepare_ratio_data(param_distribution_all_2, "Cmax")

auc_data_3  <- prepare_ratio_data(param_distribution_all_3, "AUC")
cmin_data_3 <- prepare_ratio_data(param_distribution_all_3, "CMIN")
cmax_data_3 <- prepare_ratio_data(param_distribution_all_3, "Cmax")

auc_data_10  <- prepare_ratio_data(param_distribution_all_10, "AUC")
cmin_data_10 <- prepare_ratio_data(param_distribution_all_10, "CMIN")
cmax_data_10 <- prepare_ratio_data(param_distribution_all_10, "Cmax")


# Prepare data for each number of observations
auc_all <- bind_rows(
  auc_data  %>% mutate(Obs = "1"),
  auc_data_2  %>% mutate(Obs = "2"),
  auc_data_3  %>% mutate(Obs = "3"),
  auc_data_10 %>% mutate(Obs = "10")
)

cmax_all <- bind_rows(
  cmax_data  %>% mutate(Obs = "1"),
  cmax_data_2  %>% mutate(Obs = "2"),
  cmax_data_3  %>% mutate(Obs = "3"),
  cmax_data_10 %>% mutate(Obs = "10")
)

cmin_all <- bind_rows(
  cmin_data  %>% mutate(Obs = "1"),
  cmin_data_2  %>% mutate(Obs = "2"),
  cmin_data_3  %>% mutate(Obs = "3"),
  cmin_data_10 %>% mutate(Obs = "10")
)

# Combine all three outcomes
combined_data <- bind_rows(
  auc_all  %>% mutate(Parameter = "AUC"),
  cmax_all %>% mutate(Parameter = "Cmax"),
  cmin_all %>% mutate(Parameter = "Cmin")) %>%
  mutate(
    method = factor(method, levels = method_order),
    Obs = factor(Obs, levels = c("1", "2", "3", "10")),
    Parameter = factor(Parameter, levels = c("AUC", "Cmax", "Cmin")))

mdape_data <- combined_data %>%
  group_by(Parameter, method, Obs) %>%
  summarise(
    MdAPE = median(abs(ratio - 1), na.rm = TRUE) * 100,
    .groups = "drop"
  ) %>%
  mutate(MdAPE_label = paste0(round(MdAPE, 0)))


combined_boxplot <- ggplot(combined_data,
                           aes(x = Obs, y = ratio, fill = Obs)) +
  geom_boxplot(outlier.shape = NA,
               alpha = 0.8,
               width = 0.7) +
  geom_text(data = mdape_data,
            aes(x = Obs, y = 1.85, label = MdAPE_label),
            inherit.aes = FALSE,
            size = 3,
            vjust = 0) +
  geom_hline(yintercept = c(0.8, 1.25),
             linetype = "dashed",
             colour = "black",
             linewidth = 0.8) +
  facet_grid(Parameter ~ method,
             scales = "fixed") +
  scale_fill_manual(
    name = "Number of observations",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  coord_cartesian(ylim = c(0, 4)) +
  labs(x = "Number of observations",
       y = "Predicted / observed") +
  theme_bw() +
  theme(
    legend.position = "bottom",
    strip.background = element_rect(fill = "white"),
    strip.text = element_text(size = 13, face = "bold"),
    axis.text.x = element_text(size = 9),
    axis.text.y = element_text(size = 9),
    axis.title = element_text(size = 13),
    panel.spacing = unit(0.5, "lines"))

combined_boxplot


ggsave(here("amoxicillinaposterioripaper/Cross_validation/Boxplot_MdAPE.jpg"), plot = combined_boxplot, width = 9, height = 7, units = "in", dpi = 900)