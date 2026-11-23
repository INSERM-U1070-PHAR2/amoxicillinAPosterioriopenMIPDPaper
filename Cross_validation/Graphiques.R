library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)
library(purrr)
library(tidyverse)
library(here)


here::i_am("amoxicillinaposterioripaper/Cross_validation/Graphiques.R")

Multiple_observations_raw <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Carlier/Multiple_observations.csv"))

Multiple_observations_raw <- Multiple_observations_raw %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup() #%>%
#filter(Obs == 1)

Multiple_observations <- Multiple_observations_raw %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Fournier", "Mellon", "Rambaud", "Averaging", "XGBoost", "NN", "LSTM", "PINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10))) 

mult_obs <- ggplot(
  Multiple_observations,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 200),
    breaks = seq(0, 200, by = 20),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)",
    title = "Evaluated on Carlier") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs

ggsave(here("amoxicillinaposterioripaper/Cross_validation/Multiple_observations_Carlier.jpg"), plot = mult_obs, width = 6, height = 10, units = "in", dpi = 600)





Multiple_observations_raw_fournier <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Fournier/Multiple_observations.csv"))

Multiple_observations_raw_fournier <- Multiple_observations_raw_fournier %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup() #%>%
#filter(Obs == 1)

Multiple_observations_fournier <- Multiple_observations_raw_fournier %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Carlier", "Mellon", "Rambaud", "Averaging", "XGBoost", "NN", "LSTM", "PINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10))) 

mult_obs_fournier <- ggplot(
  Multiple_observations_fournier,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 200),
    breaks = seq(0, 200, by = 20),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)",
    title = "Evaluated on Fournier") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs_fournier

ggsave(here("amoxicillinaposterioripaper/Cross_validation/Multiple_observations_Fournier.jpg"), plot = mult_obs_fournier, width = 6, height = 10, units = "in", dpi = 600)


Multiple_observations_raw_mellon <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Mellon/Multiple_observations.csv"))

Multiple_observations_raw_mellon <- Multiple_observations_raw_mellon %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup() #%>%
#filter(Obs == 1)

Multiple_observations_mellon <- Multiple_observations_raw_mellon %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Carlier", "Fournier", "Rambaud", "Averaging", "XGBoost", "NN", "LSTM", "PINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

mult_obs_mellon <- ggplot(
  Multiple_observations_mellon,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 200),
    breaks = seq(0, 200, by = 20),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)",
    title = "Evaluated on Mellon") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs_mellon

ggsave(here("amoxicillinaposterioripaper/Cross_validation/Multiple_observations_Mellon.jpg"), plot = mult_obs_mellon, width = 6, height = 10, units = "in", dpi = 600)




Multiple_observations_raw_rambaud <- read.csv(here("amoxicillinaposterioripaper/Cross_validation/Rambaud/Multiple_observations.csv"))

Multiple_observations_raw_rambaud <- Multiple_observations_raw_rambaud %>%
  group_by(Method, Obs) %>%
  mutate(
    Parameter = ifelse(
      Parameter == "CMIN" & value == max(value[Parameter == "CMIN"], na.rm = TRUE) &
        sum(Parameter == "CMIN") > 1,
      "LLOQ",
      Parameter)) %>%
  ungroup()

Multiple_observations_rambaud <- Multiple_observations_raw_rambaud %>%
  filter(Parameter != "TOVERMIC") %>%
  filter(Parameter != "LLOQ") %>%
  filter(Parameter != "CL") %>%
  filter(Parameter != "Vc") %>%
  filter(Parameter != "Q") %>%
  filter(Parameter != "Vp") %>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Carlier", "Fournier", "Mellon", "Averaging", "XGBoost", "NN", "LSTM", "PINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

mult_obs_rambaud <- ggplot(
  Multiple_observations_rambaud,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 200),
    breaks = seq(0, 200, by = 20),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)",
    title = "Evaluated on Rambaud") +
  theme_bw(base_size = 15) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 17,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs_rambaud

ggsave(here("amoxicillinaposterioripaper/Cross_validation/Multiple_observations_Rambaud.jpg"), plot = mult_obs_rambaud, width = 6, height = 10, units = "in", dpi = 600)


# Pool the results for the three cohorts (without Rambaud)
Multiple_observations_raw <- Multiple_observations_raw %>%
  filter(!Parameter %in% c("LLOQ", "CL", "Q", "Vc", "Vp")) %>%
  filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud")) %>%
  rename(Carlier = value)


Multiple_observations_raw_fournier <- Multiple_observations_raw_fournier %>%
  filter(!Parameter %in% c("LLOQ", "CL", "Q", "Vc", "Vp")) %>%
  filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud")) %>%
  rename(Fournier = value)

Multiple_observations_raw_mellon <- Multiple_observations_raw_mellon %>%
  filter(!Parameter %in% c("LLOQ", "CL", "Q", "Vc", "Vp")) %>%
  filter(!Method %in% c("Carlier", "Fournier", "Mellon", "Rambaud")) %>%
  rename(Mellon = value)

mult_2 <- merge(Multiple_observations_raw, Multiple_observations_raw_fournier, by = c("Parameter", "Method", "Obs"))

mult_3 <- merge(mult_2, Multiple_observations_raw_mellon, by = c("Parameter", "Method", "Obs"))

mult_final <- mult_3 %>%
  mutate(value = rowMeans(across(c(Carlier, Fournier, Mellon)))) %>%
  tidyr::drop_na()%>%
  mutate(
    Parameter = factor(Parameter, levels = c("AUC", "CMAX", "CMIN")),
    Method = factor(
      Method,
      levels = c("Averaging", "XGBoost", "NN", "LSTM", "PINN", "NN_ODE")),
    Obs = factor(Obs, levels = c(1, 2, 3, 10)))

mult_obs_pooled <- ggplot(
  mult_final,
  aes(x = Method, y = value, fill = Obs)) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7) +
  facet_grid(
    rows = vars(Parameter)) +
  scale_y_continuous(
    limits = c(0, 200),
    breaks = seq(0, 200, by = 20),
    expand = expansion(mult = c(0, 0.05))) +
  scale_fill_manual(
    name = "Number of samples",
    values = c(
      "1" = "deepskyblue2",
      "2" = "darkorange1",
      "3" = "aquamarine3",
      "10" = "deeppink4")) +
  labs(
    x = NULL,
    y = "rRMSE (%)",
    title = "Cross-validation") +
  theme_bw(base_size = 13) +
  theme(
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    axis.text.x = element_text(
      size = 14,
      angle = 45,
      hjust = 1,
      vjust = 1),
    axis.text.y = element_text(
      size = 11),
    strip.text = element_text(face = "bold"))

mult_obs_pooled

ggsave(here("amoxicillinaposterioripaper/Cross_validation/Multiple_observations_pooled.jpg"), plot = mult_obs_pooled, width = 6, height = 7, units = "in", dpi = 600)
